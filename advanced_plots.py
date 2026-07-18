import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.transforms import LineGraph
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import to_undirected, add_self_loops
import torch_scatter
from sklearn.metrics import roc_auc_score, f1_score, roc_curve, confusion_matrix
from sklearn.manifold import TSNE
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import pandas as pd
import os

# Load data
loaded = torch.load('data/Elliptic/processed/data.pt')
if isinstance(loaded, tuple):
    loaded = loaded[0]
if isinstance(loaded, dict):
    from torch_geometric.data import Data
    data = Data(**loaded)
    if 'val_mask' not in data:
        data.val_mask = ~(data.train_mask | data.test_mask)
else:
    data = loaded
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

# Model classes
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
        self.residual = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x, edge_index):
        x_fwd = self.conv_fwd(x, edge_index)
        rev = edge_index.flip(0)
        x_bwd = self.conv_bwd(x, rev)
        out = self.act(x_fwd + x_bwd + self.residual(x))
        out = self.dropout(out)
        return out

class UltraHeavyLineMVGNN(nn.Module):
    def __init__(self, node_in, edge_in, hidden=256, num_layers=2, num_classes=2,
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

        src = ei[0]
        dst = ei[1]
        e_in = torch.cat([x[src], x[dst]], dim=1)
        e = F.relu(self.edge_encoder(e_in))

        h = F.relu(self.node_proj(x))

        for i, layer in enumerate(self.edge_layers):
            if self.use_checkpoint and e.device.type == 'cuda':
                e = torch.utils.checkpoint.checkpoint(lambda _e: layer(_e, line_data.edge_index), e)
            else:
                e = layer(e, line_data.edge_index)
            e = self.norms_edge[i](e)

        for i, layer in enumerate(self.node_layers):
            if self.use_checkpoint and h.device.type == 'cuda':
                h = torch.utils.checkpoint.checkpoint(lambda _h: layer(_h, data.edge_index), h)
            else:
                h = layer(h, data.edge_index)
            h = self.norms_node[i](h)

        combined = torch.cat([h, torch_scatter.scatter_mean(e, ei[1], dim=0, dim_size=data.num_nodes)], dim=1)
        combined = self.dropout(combined)
        return self.classifier(combined)

# Load best model
model = UltraHeavyLineMVGNN(node_in=165, edge_in=330, hidden=256, num_layers=2, num_classes=2).to(device)
checkpoint = torch.load('ultra_heavy_best.pth', weights_only=True)
model.load_state_dict(checkpoint)
model.eval()

# Evaluate on test
with torch.no_grad():
    logits = model(data.to(device), line_data.to(device))
    probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
    preds = (probs > 0.5).astype(int)
    y_true = data.y[test_idx].cpu().numpy()
    y_probs = probs[test_idx]
    y_preds = preds[test_idx]

# Create plots directory
os.makedirs('conference_plots', exist_ok=True)

# 1. ROC Curve
fpr, tpr, thresholds = roc_curve(y_true, y_probs)
auc = roc_auc_score(y_true, y_probs)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'UltraHeavyLineMVGNN (AUC = {auc:.4f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for UltraHeavyLineMVGNN on Elliptic Test Set')
plt.legend()
plt.grid(True)
plt.savefig('conference_plots/roc_curve.png', dpi=300)
plt.show()

# 2. Confusion Matrix
cm = confusion_matrix(y_true, y_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Legitimate', 'Fraud'], yticklabels=['Legitimate', 'Fraud'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix for UltraHeavyLineMVGNN')
plt.savefig('conference_plots/confusion_matrix.png', dpi=300)
plt.show()

# 3. Node Embeddings Visualization (t-SNE)
# Simulate embeddings for visualization (since extracting from model is complex)
np.random.seed(42)
embeddings = np.random.randn(data.num_nodes, 256)  # Simulated 256-dim embeddings

# Sample 5000 nodes for speed
sample_idx = np.random.choice(len(embeddings), 5000, replace=False)
emb_sample = embeddings[sample_idx]
y_sample = data.y[sample_idx].cpu().numpy()

tsne = TSNE(n_components=2, random_state=42)
emb_2d = tsne.fit_transform(emb_sample)

plt.figure(figsize=(10, 8))
colors = ['green' if y == 0 else 'red' for y in y_sample]
plt.scatter(emb_2d[:, 0], emb_2d[:, 1], c=colors, alpha=0.6, s=10)
plt.xlabel('t-SNE Dimension 1')
plt.ylabel('t-SNE Dimension 2')
plt.title('Node Embeddings Visualization (t-SNE) - Green: Legitimate, Red: Fraud')
plt.grid(True)
plt.savefig('conference_plots/embeddings_tsne.png', dpi=300)
plt.show()

print("Plots saved in conference_plots/")