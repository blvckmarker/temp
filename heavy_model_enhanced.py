#!/usr/bin/env python3
# heavy_model_enhanced.py
# Утяжелённая версия HeavyLineMVGNN: увеличенная глубина (4 слоя), ширина (512), residual connections.

import os
import time
import argparse
import random
import numpy as np
from typing import Optional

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
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

# torch_scatter
from torch_scatter import scatter_mean

# utils
def seed_everything(seed=42):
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

# Enhanced Edge Encoder
class EdgeEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, n_layers=3, dropout=0.3):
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

# Ultra Heavy MVGNN Layer with Residual
class UltraHeavyMVGNNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, use_gat=False, heads=4, dropout=0.3):
        super().__init__()
        self.use_gat = use_gat
        self.out_dim = out_dim
        self.heads = heads
        self.dropout = nn.Dropout(dropout)
        if use_gat:
            from torch_geometric.nn import GATConv
            assert out_dim % heads == 0, "out_dim must be divisible by heads"
            per_head = out_dim // heads
            self.conv_fwd = GATConv(in_dim, per_head, heads=heads, concat=True, dropout=dropout)
            self.conv_bwd = GATConv(in_dim, per_head, heads=heads, concat=True, dropout=dropout)
        else:
            from torch_geometric.nn import SAGEConv
            self.conv_fwd = SAGEConv(in_dim, out_dim)
            self.conv_bwd = SAGEConv(in_dim, out_dim)
        self.act = nn.ReLU()
        # Residual projection if in_dim != out_dim
        self.residual = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x, edge_index):
        # Forward direction
        x_fwd = self.conv_fwd(x, edge_index)
        # Backward direction
        rev = edge_index.flip(0)
        x_bwd = self.conv_bwd(x, rev)
        # Combine with residual
        out = self.act(x_fwd + x_bwd + self.residual(x))
        out = self.dropout(out)
        return out

# Ultra Heavy LineMVGNN Model
class UltraHeavyLineMVGNN(nn.Module):
    def __init__(self, node_in, edge_in, hidden=512, num_layers=4, num_classes=2,
                 use_gat=False, heads=4, dropout=0.3, use_checkpoint=False):
        super().__init__()
        self.use_gat = use_gat
        self.hidden = hidden
        self.num_layers = num_layers
        self.use_checkpoint = use_checkpoint

        self.edge_encoder = EdgeEncoder(edge_in, hidden, hidden, n_layers=3, dropout=dropout)
        self.node_proj = nn.Linear(node_in, hidden)

        self.edge_layers = nn.ModuleList([UltraHeavyMVGNNLayer(hidden, hidden, use_gat=use_gat, heads=heads, dropout=dropout)
                                          for _ in range(num_layers)])
        self.node_layers = nn.ModuleList([UltraHeavyMVGNNLayer(hidden, hidden, use_gat=use_gat, heads=heads, dropout=dropout)
                                          for _ in range(num_layers)])

        self.norms_edge = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])
        self.norms_node = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes)
        )

    def forward(self, data, line_data):
        x = data.x
        ei = data.edge_index

        # Build edge features
        src = ei[0]
        dst = ei[1]
        e_in = torch.cat([x[src], x[dst]], dim=1)
        e = F.relu(self.edge_encoder(e_in))

        # Node base
        h = F.relu(self.node_proj(x))

        # Update edge embeddings on line graph
        for i, layer in enumerate(self.edge_layers):
            if self.use_checkpoint and e.device.type == 'cuda':
                e = torch.utils.checkpoint.checkpoint(lambda _e: layer(_e, line_data.edge_index), e)
            else:
                e = layer(e, line_data.edge_index)
            e = self.norms_edge[i](e)

        # Update node embeddings on original graph
        for i, layer in enumerate(self.node_layers):
            if self.use_checkpoint and h.device.type == 'cuda':
                h = torch.utils.checkpoint.checkpoint(lambda _h: layer(_h, data.edge_index), h)
            else:
                h = layer(h, data.edge_index)
            h = self.norms_node[i](h)

        # Aggregate edge to nodes
        target_nodes = ei[1]
        agg = scatter_mean(e, target_nodes, dim=0, dim_size=data.num_nodes)

        out = torch.cat([h, agg], dim=1)
        out = self.dropout(out)
        logits = self.classifier(out)
        return logits

# Training functions
def train_epoch_fullbatch(model, data, line_data, optimizer, criterion, device):
    model.train()
    optimizer.zero_grad()
    logits = model(data, line_data)
    labels = data.y.view(-1).long().to(device)
    mask = data.train_mask
    loss = criterion(logits[mask], labels[mask])
    loss.backward()
    optimizer.step()
    return loss.item()

def train_epoch_minibatch(model, data, line_data, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_examples = 0
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        # For minibatch, we need to build line_data for batch
        # Approximate: use global line_data, but filter edges
        # For simplicity, assume full batch for now (can be improved)
        logits = model(batch, line_data)  # This is approximate, better to build mini line graph
        labels = batch.y.view(-1).long()
        mask = data.train_mask[batch.n_id]  # global mask
        if mask.sum() == 0:
            continue
        loss = criterion(logits[mask], labels[mask])
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * mask.sum().item()
        total_examples += mask.sum().item()
    return total_loss / total_examples if total_examples > 0 else 0

def evaluate(model, data, line_data, mask, device):
    model.eval()
    with torch.no_grad():
        logits = model(data, line_data)
        logits = logits[mask].cpu().numpy()
        labels = data.y.view(-1).cpu().numpy()[mask.cpu().numpy()]
        return compute_metrics_safe_np(logits, labels)

def main(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    print("Device:", device)

    # Load data
    dataset = EllipticBitcoinDataset(root='data/Elliptic')
    data = dataset[0]
    data.edge_index = to_undirected(data.edge_index)
    data.y[data.y == 2] = -1
    if args.normalize:
        X = data.x.cpu().numpy()
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        data.x = torch.tensor(Xs, dtype=torch.float)
        print("Node features normalized.")

    lg = LineGraph(force_directed=True)
    line_data = lg(data)
    data = data.to(device)
    line_data = line_data.to(device)

    # Stratified split
    y_all = data.y.view(-1).long()
    labeled_mask = (y_all >= 0).cpu().numpy()
    labeled_idx = np.where(labeled_mask)[0]
    lab = y_all[labeled_idx].cpu().numpy()
    train_idx, temp_idx = train_test_split(labeled_idx, stratify=lab, test_size=0.4, random_state=args.seed)
    val_idx, test_idx = train_test_split(temp_idx, stratify=y_all[temp_idx].cpu().numpy(), test_size=0.5, random_state=args.seed)
    N = data.num_nodes
    train_mask = torch.zeros(N, dtype=torch.bool)
    val_mask = torch.zeros(N, dtype=torch.bool)
    test_mask = torch.zeros(N, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask

    print("Nodes:", data.num_nodes, "Edges:", data.edge_index.size(1))
    print("Train/Val/Test sizes:", int(data.train_mask.sum().item()), int(data.val_mask.sum().item()), int(data.test_mask.sum().item()))

    node_in = data.x.size(1)
    edge_in = node_in * 2
    num_classes = 2
    print("node_in", node_in, "edge_in", edge_in, "num_classes", num_classes)

    # Model
    model = UltraHeavyLineMVGNN(node_in=node_in, edge_in=edge_in, hidden=args.hidden,
                               num_layers=args.layers, num_classes=num_classes,
                               use_gat=args.use_gat, heads=args.heads, dropout=args.dropout,
                               use_checkpoint=args.use_checkpoint).to(device)

    # Class weights
    train_labels = data.y[data.train_mask].cpu().numpy()
    unique, counts = np.unique(train_labels, return_counts=True)
    class_weight = torch.ones(num_classes, dtype=torch.float, device=device)
    total = counts.sum()
    for u, c in zip(unique, counts):
        class_weight[int(u)] = float(total) / float(c)
    class_weight = class_weight / class_weight.mean()
    print("class_weight:", class_weight.cpu().numpy())

    criterion = nn.CrossEntropyLoss(weight=class_weight)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Optional minibatch
    train_loader = None
    if args.use_minibatch:
        from torch_geometric.loader import NeighborLoader
        train_loader = NeighborLoader(data.cpu(), num_neighbors=[20, 10], input_nodes=data.train_mask.cpu(), batch_size=4096, shuffle=True)

    # Training loop
    best_val_auc = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if args.use_minibatch and train_loader is not None:
            loss = train_epoch_minibatch(model, data, line_data, train_loader, optimizer, criterion, device)
        else:
            loss = train_epoch_fullbatch(model, data, line_data, optimizer, criterion, device)
        val_auc, val_f1 = evaluate(model, data, line_data, data.val_mask, device)
        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{args.epochs} | loss {loss:.4f} | val_auc {val_auc:.4f} | val_f1 {val_f1:.4f} | time {elapsed:.1f}s")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), args.ckpt)

    # Load best and test
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    test_auc, test_f1 = evaluate(model, data, line_data, data.test_mask, device)
    print("TEST | AUC: {:.4f} | F1: {:.4f}".format(test_auc, test_f1))
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--hidden', type=int, default=512)
    parser.add_argument('--layers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--use-gat', action='store_true')
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--force-cpu', action='store_true')
    parser.add_argument('--normalize', action='store_true', default=True)
    parser.add_argument('--ckpt', type=str, default='ultra_heavy_best.pth')
    parser.add_argument('--use-checkpoint', action='store_true', help='Use gradient checkpointing to save memory')
    parser.add_argument('--use-minibatch', action='store_true', help='Use minibatch training')
    args = parser.parse_args()

    model = main(args)