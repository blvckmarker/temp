#!/usr/bin/env python3
# model_comparison.py
# Скрипт для сравнения версий модели HeavyLineMVGNN: baseline vs. доработки.
# Запускает обучение с разными конфигами и строит графики для конференции.

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# PyG
from torch_geometric.datasets import EllipticBitcoinDataset
from torch_geometric.transforms import LineGraph
from torch_geometric.utils import to_undirected
from torch_geometric.loader import NeighborLoader

# sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score

# torch_scatter
from torch_scatter import scatter_mean

# utils
def seed_everything(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def compute_metrics_safe_np(logits_np, labels_np):
    if logits_np.ndim == 1:
        probs = logits_np
        preds = (probs > 0.5).astype(int)
    else:
        ex = np.exp(logits_np - logits_np.max(axis=1, keepdims=True))
        probs = ex[:,1] / ex.sum(axis=1, keepdims=True).squeeze()
        preds = np.argmax(logits_np, axis=1)

    uniq = np.unique(labels_np)
    auc = roc_auc_score(labels_np, probs) if len(uniq) > 1 else float('nan')
    avg = 'binary' if len(uniq) == 2 else 'macro'
    f1 = f1_score(labels_np, preds, average=avg, zero_division=0)
    return auc, f1

# Simple MLP edge encoder
class EdgeEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, n_layers=2, dropout=0.3):
        super().__init__()
        layers = []
        cur = in_dim
        for i in range(n_layers - 1):
            layers.append(nn.Linear(cur, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            cur = hidden_dim
        layers.append(nn.Linear(cur, out_dim))
        self.mlp = nn.Sequential(*layers)
    def forward(self, x):
        return self.mlp(x)

# Baseline SAGE layer
class BaselineLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        from torch_geometric.nn import SAGEConv
        self.conv = SAGEConv(in_dim, out_dim)
        self.act = nn.ReLU()
    def forward(self, x, edge_index):
        return self.act(self.conv(x, edge_index))

# Enhanced MVGNN layer
class EnhancedMVGNNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, use_bidirectional=False):
        super().__init__()
        from torch_geometric.nn import SAGEConv
        self.conv_fwd = SAGEConv(in_dim, out_dim)
        self.conv_bwd = SAGEConv(in_dim, out_dim) if use_bidirectional else None
        self.act = nn.ReLU()
        self.use_bidirectional = use_bidirectional

    def forward(self, x, edge_index):
        x_fwd = self.conv_fwd(x, edge_index)
        if self.use_bidirectional:
            rev = edge_index.flip(0)
            x_bwd = self.conv_bwd(x, rev)
            out = self.act(x_fwd + x_bwd)
        else:
            out = self.act(x_fwd)
        return out

# Model versions
class BaselineModel(nn.Module):
    """Baseline: SAGEConv on original graph, no edge features, 1 layer."""
    def __init__(self, node_in, num_classes=2, hidden=256):
        super().__init__()
        self.node_proj = nn.Linear(node_in, hidden)
        self.layer = BaselineLayer(hidden, hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden, num_classes)
        )
    def forward(self, data):
        x = F.relu(self.node_proj(data.x))
        x = self.layer(x, data.edge_index)
        return self.classifier(x)

class EdgeFeaturesModel(nn.Module):
    """+ Edge features: Add edge encoding and aggregation."""
    def __init__(self, node_in, edge_in, num_classes=2, hidden=256):
        super().__init__()
        self.edge_encoder = EdgeEncoder(edge_in, hidden, hidden)
        self.node_proj = nn.Linear(node_in, hidden)
        self.layer = BaselineLayer(hidden, hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, hidden),  # concat node + agg edge
            nn.ReLU(),
            nn.Linear(hidden, num_classes)
        )
    def forward(self, data):
        # Build edge features
        ei = data.edge_index
        e_in = torch.cat([data.x[ei[0]], data.x[ei[1]]], dim=1)
        e = F.relu(self.edge_encoder(e_in))
        # Node
        h = F.relu(self.node_proj(data.x))
        h = self.layer(h, data.edge_index)
        # Aggregate
        agg = scatter_mean(e, ei[1], dim=0, dim_size=data.num_nodes)
        out = torch.cat([h, agg], dim=1)
        return self.classifier(out)

class LineGraphModel(nn.Module):
    """+ Line graph: Updates on line graph."""
    def __init__(self, node_in, edge_in, num_classes=2, hidden=256):
        super().__init__()
        self.edge_encoder = EdgeEncoder(edge_in, hidden, hidden)
        self.node_proj = nn.Linear(node_in, hidden)
        self.edge_layer = BaselineLayer(hidden, hidden)
        self.node_layer = BaselineLayer(hidden, hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes)
        )
    def forward(self, data, line_data):
        # Edge on line graph
        e_in = torch.cat([data.x[data.edge_index[0]], data.x[data.edge_index[1]]], dim=1)
        e = F.relu(self.edge_encoder(e_in))
        e = self.edge_layer(e, line_data.edge_index)
        # Node on original
        h = F.relu(self.node_proj(data.x))
        h = self.node_layer(h, data.edge_index)
        # Aggregate
        agg = scatter_mean(e, data.edge_index[1], dim=0, dim_size=data.num_nodes)
        out = torch.cat([h, agg], dim=1)
        return self.classifier(out)

class BidirectionalModel(nn.Module):
    """+ Bidirectional: Forward + backward updates."""
    def __init__(self, node_in, edge_in, num_classes=2, hidden=256):
        super().__init__()
        self.edge_encoder = EdgeEncoder(edge_in, hidden, hidden)
        self.node_proj = nn.Linear(node_in, hidden)
        self.edge_layer = EnhancedMVGNNLayer(hidden, hidden, use_bidirectional=True)
        self.node_layer = EnhancedMVGNNLayer(hidden, hidden, use_bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes)
        )
    def forward(self, data, line_data):
        e_in = torch.cat([data.x[data.edge_index[0]], data.x[data.edge_index[1]]], dim=1)
        e = F.relu(self.edge_encoder(e_in))
        e = self.edge_layer(e, line_data.edge_index)
        h = F.relu(self.node_proj(data.x))
        h = self.node_layer(h, data.edge_index)
        agg = scatter_mean(e, data.edge_index[1], dim=0, dim_size=data.num_nodes)
        out = torch.cat([h, agg], dim=1)
        return self.classifier(out)

class FullModel(nn.Module):
    """Full HeavyLineMVGNN: All features, multiple layers."""
    def __init__(self, node_in, edge_in, num_classes=2, hidden=256, num_layers=2):
        super().__init__()
        self.edge_encoder = EdgeEncoder(edge_in, hidden, hidden)
        self.node_proj = nn.Linear(node_in, hidden)
        self.edge_layers = nn.ModuleList([EnhancedMVGNNLayer(hidden, hidden, use_bidirectional=True) for _ in range(num_layers)])
        self.node_layers = nn.ModuleList([EnhancedMVGNNLayer(hidden, hidden, use_bidirectional=True) for _ in range(num_layers)])
        self.norms_edge = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])
        self.norms_node = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, num_classes)
        )
    def forward(self, data, line_data):
        e_in = torch.cat([data.x[data.edge_index[0]], data.x[data.edge_index[1]]], dim=1)
        e = F.relu(self.edge_encoder(e_in))
        for i, layer in enumerate(self.edge_layers):
            e = layer(e, line_data.edge_index)
            e = self.norms_edge[i](e)
        h = F.relu(self.node_proj(data.x))
        for i, layer in enumerate(self.node_layers):
            h = layer(h, data.edge_index)
            h = self.norms_node[i](h)
        agg = scatter_mean(e, data.edge_index[1], dim=0, dim_size=data.num_nodes)
        out = torch.cat([h, agg], dim=1)
        out = self.dropout(out)
        return self.classifier(out)

# Training function
def train_epoch(model, data, line_data, optimizer, criterion, device, version):
    model.train()
    optimizer.zero_grad()
    if 'Line' in version or 'Bidirectional' in version or 'Full' in version:
        logits = model(data, line_data)
    else:
        logits = model(data)
    labels = data.y.view(-1).long().to(device)
    mask = data.train_mask
    loss = criterion(logits[mask], labels[mask])
    loss.backward()
    optimizer.step()
    return loss.item()

def evaluate(model, data, line_data, mask, device, version):
    model.eval()
    with torch.no_grad():
        if 'Line' in version or 'Bidirectional' in version or 'Full' in version:
            logits = model(data, line_data)
        else:
            logits = model(data)
        logits = logits[mask].cpu().numpy()
        labels = data.y.view(-1).cpu().numpy()[mask.cpu().numpy()]
        return compute_metrics_safe_np(logits, labels)

def run_experiment(version, epochs=50, hidden=128, seed=42):
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load data
    dataset = EllipticBitcoinDataset(root='data/Elliptic')
    data = dataset[0]
    data.edge_index = to_undirected(data.edge_index)
    data.y[data.y == 2] = -1  # exclude unknown
    labeled = (data.y >= 0).nonzero(as_tuple=False).view(-1)
    perm = torch.randperm(labeled.size(0))
    n_train = int(0.6 * len(labeled))
    n_val = int(0.2 * len(labeled))
    train_idx = labeled[perm[:n_train]]
    val_idx = labeled[perm[n_train:n_train+n_val]]
    test_idx = labeled[perm[n_train+n_val:]]
    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask

    # Normalize
    X = data.x.cpu().numpy()
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    data.x = torch.tensor(Xs, dtype=torch.float)

    data = data.to(device)
    line_data = None
    if 'Line' in version or 'Bidirectional' in version or 'Full' in version:
        lg = LineGraph(force_directed=True)
        line_data = lg(data).to(device)

    node_in = data.x.size(1)
    edge_in = node_in * 2
    num_classes = 2

    # Model
    if version == 'Baseline':
        model = BaselineModel(node_in, num_classes, hidden).to(device)
    elif version == 'EdgeFeatures':
        model = EdgeFeaturesModel(node_in, edge_in, num_classes, hidden).to(device)
    elif version == 'LineGraph':
        model = LineGraphModel(node_in, edge_in, num_classes, hidden).to(device)
    elif version == 'Bidirectional':
        model = BidirectionalModel(node_in, edge_in, num_classes, hidden).to(device)
    elif version == 'Full':
        model = FullModel(node_in, edge_in, num_classes, hidden, num_layers=2).to(device)

    # Training
    train_labels = data.y[data.train_mask].cpu().numpy()
    unique, counts = np.unique(train_labels, return_counts=True)
    class_weight = torch.ones(num_classes, dtype=torch.float, device=device)
    total = counts.sum()
    for u, c in zip(unique, counts):
        class_weight[int(u)] = float(total) / float(c)
    class_weight = class_weight / class_weight.mean()
    criterion = nn.CrossEntropyLoss(weight=class_weight)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    results = {'epochs': [], 'train_loss': [], 'val_auc': [], 'val_f1': []}
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, data, line_data, optimizer, criterion, device, version)
        val_auc, val_f1 = evaluate(model, data, line_data, data.val_mask, device, version)
        results['epochs'].append(epoch)
        results['train_loss'].append(loss)
        results['val_auc'].append(val_auc)
        results['val_f1'].append(val_f1)
        print(f"{version} Epoch {epoch}: loss {loss:.4f}, val_auc {val_auc:.4f}, val_f1 {val_f1:.4f}")

    # Final test
    test_auc, test_f1 = evaluate(model, data, line_data, data.test_mask, device, version)
    results['test_auc'] = test_auc
    results['test_f1'] = test_f1
    print(f"{version} TEST: AUC {test_auc:.4f}, F1 {test_f1:.4f}")
    return results

def plot_comparison(all_results, out_dir='comparison_plots'):
    os.makedirs(out_dir, exist_ok=True)
    versions = list(all_results.keys())
    colors = ['blue', 'orange', 'green', 'red', 'purple']

    # Val AUC curves
    plt.figure(figsize=(10,6))
    for i, v in enumerate(versions):
        plt.plot(all_results[v]['epochs'], all_results[v]['val_auc'], label=v, color=colors[i])
    plt.xlabel('Epoch')
    plt.ylabel('Validation AUC')
    plt.title('Validation AUC Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'val_auc_comparison.png'), dpi=200)
    plt.close()

    # Val F1 curves
    plt.figure(figsize=(10,6))
    for i, v in enumerate(versions):
        plt.plot(all_results[v]['epochs'], all_results[v]['val_f1'], label=v, color=colors[i])
    plt.xlabel('Epoch')
    plt.ylabel('Validation F1')
    plt.title('Validation F1 Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'val_f1_comparison.png'), dpi=200)
    plt.close()

    # Final test metrics bar
    test_aucs = [all_results[v]['test_auc'] for v in versions]
    test_f1s = [all_results[v]['test_f1'] for v in versions]
    x = np.arange(len(versions))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8,5))
    ax.bar(x - width/2, test_aucs, width, label='Test AUC', color='skyblue')
    ax.bar(x + width/2, test_f1s, width, label='Test F1', color='salmon')
    ax.set_xticks(x)
    ax.set_xticklabels(versions, rotation=45)
    ax.set_ylabel('Metric')
    ax.set_title('Final Test Metrics Comparison')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'test_metrics_comparison.png'), dpi=200)
    plt.close()

    print(f"Plots saved in {out_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--outdir', type=str, default='comparison_plots')
    args = parser.parse_args()

    versions = ['Baseline', 'EdgeFeatures', 'LineGraph', 'Bidirectional', 'Full']
    all_results = {}
    for v in versions:
        print(f"\nRunning {v}...")
        all_results[v] = run_experiment(v, epochs=args.epochs, hidden=args.hidden, seed=args.seed)

    plot_comparison(all_results, args.outdir)