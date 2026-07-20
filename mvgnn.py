# !pip install torch_geometric torch-scatter

import torch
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
from torch_geometric.transforms import LineGraph
# sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, precision_recall_curve
from torch_geometric.nn import GATConv, SAGEConv
from torch_scatter import scatter_mean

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


class HeavyMVGNNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, use_gat=False, heads=4):
        super().__init__()
        self.use_gat = use_gat
        self.out_dim = out_dim
        self.heads = heads
        if use_gat:
            # GATConv(in_channels, out_channels_per_head, heads)
            assert out_dim % heads == 0, "out_dim must be divisible by heads"
            per_head = out_dim // heads
            self.conv_fwd = GATConv(in_dim, per_head, heads=heads, concat=True)
            self.conv_bwd = GATConv(in_dim, per_head, heads=heads, concat=True)
        else:
            self.conv_fwd = SAGEConv(in_dim, out_dim)
            self.conv_bwd = SAGEConv(in_dim, out_dim)
        self.act = nn.ReLU()

    def forward(self, x, edge_index):
        # forward direction
        x_fwd = self.conv_fwd(x, edge_index)
        rev = edge_index.flip(0)
        x_bwd = self.conv_bwd(x, rev)
        out = self.act(x_fwd + x_bwd)
        return out

# Heavy LineMVGNN model
class HeavyLineMVGNN(nn.Module):
    def __init__(self, node_in, edge_in, hidden=256, num_layers=3, num_classes=2,
                 use_gat=False, heads=4, dropout=0.3, use_edge_encoder=True, use_checkpoint=False):
        super().__init__()
        self.use_gat = use_gat
        self.hidden = hidden
        self.num_layers = num_layers
        self.use_edge_encoder = use_edge_encoder
        self.use_checkpoint = use_checkpoint

        if use_edge_encoder:
            self.edge_encoder = EdgeEncoder(edge_in, hidden, hidden, n_layers=2, dropout=dropout)
        else:
            self.edge_proj = nn.Linear(edge_in, hidden)

        self.node_proj = nn.Linear(node_in, hidden)

        self.edge_layers = nn.ModuleList([HeavyMVGNNLayer(hidden, hidden, use_gat=use_gat, heads=heads)
                                          for _ in range(num_layers)])
        self.node_layers = nn.ModuleList([HeavyMVGNNLayer(hidden, hidden, use_gat=use_gat, heads=heads)
                                          for _ in range(num_layers)])

        self.norms_edge = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])
        self.norms_node = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden, max(8, hidden//2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(8, hidden//2), num_classes)
        )

    def forward(self, data, line_data):
        # data: original Data (with x, edge_index)
        # line_data: line graph (with x, edge_index)
        x = data.x  # [N, node_in]
        ei = data.edge_index

        # build edge features embedding
        if getattr(line_data, 'x', None) is not None:
            e_in = line_data.x
        else:
            # fallback: build from node feats
            src = data.edge_index[0]
            dst = data.edge_index[1]
            e_in = torch.cat([x[src], x[dst]], dim=1)

        if self.use_edge_encoder:
            e = self.edge_encoder(e_in)
        else:
            e = F.relu(self.edge_proj(e_in))

        # node base
        h = F.relu(self.node_proj(x))

        # update edge embeddings on line graph
        for i, layer in enumerate(self.edge_layers):
            if self.use_checkpoint and e.device.type == 'cuda':
                # checkpointing: wrapper expects a function taking only inputs used as tensors
                e = torch.utils.checkpoint.checkpoint(lambda _e, idx=i: layer(_e, line_data.edge_index), e)
            else:
                e = layer(e, line_data.edge_index)
            e = self.norms_edge[i](e)

        # update node embeddings on original graph
        for i, layer in enumerate(self.node_layers):
            if self.use_checkpoint and h.device.type == 'cuda':
                h = torch.utils.checkpoint.checkpoint(lambda _h, idx=i: layer(_h, data.edge_index), h)
            else:
                h = layer(h, data.edge_index)
            h = self.norms_node[i](h)

        # aggregate edge embeddings to nodes (mean of incoming edges)
        if e is not None and e.size(0) > 0:
            target_nodes = data.edge_index[1].to(e.device)
            agg = scatter_mean(e, target_nodes, dim=0, dim_size=data.num_nodes)
        else:
            agg = torch.zeros_like(h)

        out = h + agg
        out = self.dropout(out)
        logits = self.classifier(out)
        return logits


def load_elliptic(data_root='data/Elliptic', normalize=True):
    print("Loading Elliptic dataset...")
    dataset = EllipticBitcoinDataset(root=data_root)
    data = dataset[0]
    data.edge_index = to_undirected(data.edge_index)
    return data


def ensure_line_data_x(data, line_data):
    # ensure line_data.x exists; use data.edge_attr if present, else concat node features
    if getattr(line_data, 'x', None) is None:
        if getattr(data, 'edge_attr', None) is not None:
            line_data.x = data.edge_attr.clone()
        else:
            # build from node features
            if getattr(data, 'x', None) is None:
                # no node features -> fallback to ones
                num_edges = data.edge_index.size(1)
                line_data.x = torch.ones((num_edges, 1), dtype=torch.float)
            else:
                ei = data.edge_index
                src_feats = data.x[ei[0]]
                dst_feats = data.x[ei[1]]
                line_data.x = torch.cat([src_feats, dst_feats], dim=1).clone()
    return line_data

from torch.cuda import is_available


data = load_elliptic()

lg = LineGraph(force_directed=True)
line_data = lg(data)
line_data = ensure_line_data_x(data, line_data)

device = 'gpu:0' if is_available() else 'cpu'

data = data.to(device)
line_data = line_data.to(device)

node_in = data.x.size(1)
edge_in = line_data.x.size(1) if getattr(line_data, 'x', None) is not None else (node_in * 2)

num_classes = int(data.y[data.y >= 0].max().item()) + 1

node_in = data.x.size(1)
edge_in = line_data.x.size(1) if getattr(line_data, 'x', None) is not None else (node_in * 2)

checkpoint_hidden_dim = 128
checkpoint_num_layers = 2  
checkpoint_num_classes = 2 


model_loaded = HeavyLineMVGNN(
    node_in=node_in,
    edge_in=edge_in,
    hidden=checkpoint_hidden_dim,
    num_layers=checkpoint_num_layers,
    num_classes=checkpoint_num_classes,
    use_gat=False, 
    heads=1,       
    dropout=0.3,   
    use_edge_encoder=True, 
    use_checkpoint=False 
).to(device)


model_loaded.load_state_dict(weights['model_state'])
model_loaded.eval()