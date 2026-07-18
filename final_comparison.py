import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import SAGEConv, GATConv
from torch_geometric.transforms import LineGraph
from torch_geometric.utils import to_undirected, add_self_loops
import torch_scatter
from sklearn.metrics import roc_auc_score, f1_score
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

# Load data
data = torch.load('data/Elliptic/processed/data.pt')
line_transform = LineGraph()
line_data = line_transform(data)

# Normalize node features
data.x = (data.x - data.x.mean(dim=0)) / data.x.std(dim=0)

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Split indices
train_idx = torch.where(data.train_mask)[0]
val_idx = torch.where(data.val_mask)[0]
test_idx = torch.where(data.test_mask)[0]

# Class weights
class_counts = torch.bincount(data.y[train_idx])
class_weight = class_counts.sum() / (class_counts * len(class_counts))
class_weight = class_weight.to(device)

# Models
class BaselineMVGNN(nn.Module):
    def __init__(self, node_in, edge_in, hidden, layers, num_classes):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(SAGEConv(node_in, hidden))
        for _ in range(layers - 1):
            self.layers.append(SAGEConv(hidden, hidden))
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, x, edge_index):
        for layer in self.layers:
            x = layer(x, edge_index)
            x = F.relu(x)
        return self.classifier(x)

class EdgeFeaturesMVGNN(nn.Module):
    def __init__(self, node_in, edge_in, hidden, layers, num_classes):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(SAGEConv(node_in, hidden))
        for _ in range(layers - 1):
            self.layers.append(SAGEConv(hidden, hidden))
        self.edge_encoder = nn.Linear(edge_in, hidden)
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, x, edge_index, edge_attr=None):
        if edge_attr is not None:
            edge_emb = self.edge_encoder(edge_attr)
            for i, layer in enumerate(self.layers):
                if i == 0:
                    x = layer(x, edge_index, edge_emb)
                else:
                    x = layer(x, edge_index)
                x = F.relu(x)
        else:
            for layer in self.layers:
                x = layer(x, edge_index)
                x = F.relu(x)
        return self.classifier(x)

class LineGraphMVGNN(nn.Module):
    def __init__(self, node_in, edge_in, hidden, layers, num_classes):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(SAGEConv(edge_in, hidden))
        for _ in range(layers - 1):
            self.layers.append(SAGEConv(hidden, hidden))
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, e, edge_index):
        for layer in self.layers:
            e = layer(e, edge_index)
            e = F.relu(e)
        # Aggregate back to nodes
        node_logits = torch_scatter.scatter_mean(e, edge_index[0], dim=0, dim_size=data.num_nodes)
        return self.classifier(node_logits)

class BidirectionalMVGNN(nn.Module):
    def __init__(self, node_in, edge_in, hidden, layers, num_classes):
        super().__init__()
        self.fwd_layers = nn.ModuleList()
        self.bwd_layers = nn.ModuleList()
        self.fwd_layers.append(SAGEConv(node_in, hidden))
        self.bwd_layers.append(SAGEConv(node_in, hidden))
        for _ in range(layers - 1):
            self.fwd_layers.append(SAGEConv(hidden, hidden))
            self.bwd_layers.append(SAGEConv(hidden, hidden))
        self.classifier = nn.Linear(hidden * 2, num_classes)

    def forward(self, x, edge_index):
        x_fwd = x
        x_bwd = x
        for fwd_layer, bwd_layer in zip(self.fwd_layers, self.bwd_layers):
            x_fwd = fwd_layer(x_fwd, edge_index)
            x_fwd = F.relu(x_fwd)
            x_bwd = bwd_layer(x_bwd, edge_index.flip(0))
            x_bwd = F.relu(x_bwd)
        x_combined = torch.cat([x_fwd, x_bwd], dim=-1)
        return self.classifier(x_combined)

class FullMVGNN(nn.Module):
    def __init__(self, node_in, edge_in, hidden, layers, num_classes):
        super().__init__()
        self.fwd_layers = nn.ModuleList()
        self.fwd_layers.append(SAGEConv(node_in, hidden))
        for _ in range(layers - 1):
            self.fwd_layers.append(SAGEConv(hidden, hidden))
        self.bwd_layers = nn.ModuleList()
        self.bwd_layers.append(SAGEConv(node_in, hidden))
        for _ in range(layers - 1):
            self.bwd_layers.append(SAGEConv(hidden, hidden))
        self.edge_encoder = nn.Linear(edge_in, hidden)
        self.line_layers = nn.ModuleList()
        self.line_layers.append(SAGEConv(edge_in, hidden))
        for _ in range(layers - 1):
            self.line_layers.append(SAGEConv(hidden, hidden))
        self.classifier = nn.Linear(hidden * 3, num_classes)

    def forward(self, x, edge_index, edge_attr, line_edge_index, line_x):
        # Node-level bidirectional
        x_fwd = x
        x_bwd = x
        for fwd_layer, bwd_layer in zip(self.fwd_layers, self.bwd_layers):
            x_fwd = fwd_layer(x_fwd, edge_index)
            x_fwd = F.relu(x_fwd)
            x_bwd = bwd_layer(x_bwd, edge_index.flip(0))
            x_bwd = F.relu(x_bwd)
        x_combined = torch.cat([x_fwd, x_bwd], dim=-1)

        # Edge-level
        edge_emb = self.edge_encoder(edge_attr)
        e = line_x
        for layer in self.line_layers:
            e = layer(e, line_edge_index, edge_emb)
            e = F.relu(e)
        edge_agg = torch_scatter.scatter_mean(e, line_edge_index[0], dim=0, dim_size=data.num_nodes)

        # Combine
        combined = torch.cat([x_combined, edge_agg], dim=-1)
        return self.classifier(combined)

class UltraHeavyLineMVGNN(nn.Module):
    def __init__(self, node_in, edge_in, hidden, layers, num_classes):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(UltraHeavyMVGNNLayer(edge_in, hidden))
        for _ in range(layers - 1):
            self.layers.append(UltraHeavyMVGNNLayer(hidden, hidden))
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, x, line_data):
        e = line_data.x
        for layer in self.layers:
            e = torch.utils.checkpoint.checkpoint(layer, e, line_data.edge_index, use_reentrant=False)
        node_logits = torch_scatter.scatter_mean(e, line_data.edge_index[0], dim=0, dim_size=data.num_nodes)
        return self.classifier(node_logits)

class UltraHeavyMVGNNLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_fwd = SAGEConv(in_channels, out_channels)
        self.conv_bwd = SAGEConv(in_channels, out_channels)
        self.residual = nn.Linear(in_channels, out_channels) if in_channels != out_channels else nn.Identity()
        self.act = nn.ReLU()

    def forward(self, x, edge_index):
        x_fwd = self.conv_fwd(x, edge_index)
        x_bwd = self.conv_bwd(x, edge_index.flip(0))
        residual = self.residual(x)
        out = self.act(x_fwd + x_bwd + residual)
        return out

def train_epoch(model, data, line_data, train_idx, optimizer, criterion, device):
    model.train()
    optimizer.zero_grad()
    if isinstance(model, (BaselineMVGNN, EdgeFeaturesMVGNN, BidirectionalMVGNN)):
        logits = model(data.x.to(device), data.edge_index.to(device), getattr(data, 'edge_attr', None).to(device) if hasattr(model, 'edge_encoder') else None)
    elif isinstance(model, LineGraphMVGNN):
        logits = model(line_data.x.to(device), line_data.edge_index.to(device))
    elif isinstance(model, FullMVGNN):
        logits = model(data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device), line_data.edge_index.to(device), line_data.x.to(device))
    elif isinstance(model, UltraHeavyLineMVGNN):
        logits = model(data.x.to(device), line_data.to(device))
    loss = criterion(logits[train_idx], data.y[train_idx].to(device))
    loss.backward()
    optimizer.step()
    return loss.item()

def evaluate(model, data, line_data, idx, device):
    model.eval()
    with torch.no_grad():
        if isinstance(model, (BaselineMVGNN, EdgeFeaturesMVGNN, BidirectionalMVGNN)):
            logits = model(data.x.to(device), data.edge_index.to(device), getattr(data, 'edge_attr', None).to(device) if hasattr(model, 'edge_encoder') else None)
        elif isinstance(model, LineGraphMVGNN):
            logits = model(line_data.x.to(device), line_data.edge_index.to(device))
        elif isinstance(model, FullMVGNN):
            logits = model(data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device), line_data.edge_index.to(device), line_data.x.to(device))
        elif isinstance(model, UltraHeavyLineMVGNN):
            logits = model(data.x.to(device), line_data.to(device))
        probs = F.softmax(logits[idx], dim=1)[:, 1]
        preds = (probs > 0.5).cpu().numpy()
        y_true = data.y[idx].cpu().numpy()
        auc = roc_auc_score(y_true, probs.cpu().numpy())
        f1 = f1_score(y_true, preds)
    return auc, f1

def run_model(name, model_class, **kwargs):
    print(f"Running {name}...")
    model = model_class(**kwargs).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss(weight=class_weight)

    val_aucs = []
    val_f1s = []

    for epoch in range(50):
        loss = train_epoch(model, data, line_data, train_idx, optimizer, criterion, device)
        val_auc, val_f1 = evaluate(model, data, line_data, val_idx, device)
        val_aucs.append(val_auc)
        val_f1s.append(val_f1)
        print(f"{name} Epoch {epoch+1}: loss {loss:.4f}, val_auc {val_auc:.4f}, val_f1 {val_f1:.4f}")

    test_auc, test_f1 = evaluate(model, data, line_data, test_idx, device)
    print(f"{name} TEST: AUC {test_auc:.4f}, F1 {test_f1:.4f}")
    return val_aucs, val_f1s, test_auc, test_f1

# Run all models
results = {}

# Baseline
results['Baseline'] = run_model('Baseline', BaselineMVGNN, node_in=165, edge_in=330, hidden=128, layers=2, num_classes=2)

# EdgeFeatures
results['EdgeFeatures'] = run_model('EdgeFeatures', EdgeFeaturesMVGNN, node_in=165, edge_in=330, hidden=128, layers=2, num_classes=2)

# LineGraph
results['LineGraph'] = run_model('LineGraph', LineGraphMVGNN, node_in=165, edge_in=330, hidden=128, layers=2, num_classes=2)

# Bidirectional
results['Bidirectional'] = run_model('Bidirectional', BidirectionalMVGNN, node_in=165, edge_in=330, hidden=128, layers=2, num_classes=2)

# Full
results['Full'] = run_model('Full', FullMVGNN, node_in=165, edge_in=330, hidden=128, layers=2, num_classes=2)

# UltraHeavy
results['UltraHeavy'] = run_model('UltraHeavy', UltraHeavyLineMVGNN, node_in=165, edge_in=330, hidden=256, layers=2, num_classes=2)

# Plotting
os.makedirs('final_comparison_plots', exist_ok=True)

# Val AUC curves
plt.figure(figsize=(10, 6))
for name, (val_aucs, _, _, _) in results.items():
    plt.plot(range(1, 51), val_aucs, label=name)
plt.xlabel('Epoch')
plt.ylabel('Validation AUC')
plt.title('Validation AUC Curves')
plt.legend()
plt.grid(True)
plt.savefig('final_comparison_plots/val_auc_curves.png')
plt.show()

# Val F1 curves
plt.figure(figsize=(10, 6))
for name, (_, val_f1s, _, _) in results.items():
    plt.plot(range(1, 51), val_f1s, label=name)
plt.xlabel('Epoch')
plt.ylabel('Validation F1')
plt.title('Validation F1 Curves')
plt.legend()
plt.grid(True)
plt.savefig('final_comparison_plots/val_f1_curves.png')
plt.show()

# Test metrics bar plot
test_aucs = [results[name][2] for name in results]
test_f1s = [results[name][3] for name in results]
names = list(results.keys())

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(names))
width = 0.35
ax.bar(x - width/2, test_aucs, width, label='Test AUC', alpha=0.8)
ax.bar(x + width/2, test_f1s, width, label='Test F1', alpha=0.8)
ax.set_xlabel('Model')
ax.set_ylabel('Score')
ax.set_title('Test AUC and F1 Scores')
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=45)
ax.legend()
ax.grid(True, axis='y')
plt.tight_layout()
plt.savefig('final_comparison_plots/test_metrics_bar.png')
plt.show()

# Save results to CSV
df = pd.DataFrame({
    'Model': names,
    'Test AUC': test_aucs,
    'Test F1': test_f1s
})
df.to_csv('final_comparison_plots/test_results.csv', index=False)

print("Final comparison plots saved in final_comparison_plots")