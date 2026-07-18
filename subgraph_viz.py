import torch
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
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

# Create plots directory
os.makedirs('conference_plots', exist_ok=True)

# 7. Subgraph Visualization
# Sample a small subgraph for visualization
sample_nodes = np.random.choice(data.num_nodes, 100, replace=False)
sub_edges = []
for i in range(data.edge_index.shape[1]):
    src, dst = data.edge_index[:, i]
    if src in sample_nodes and dst in sample_nodes:
        sub_edges.append((src.item(), dst.item()))

G = nx.Graph()
G.add_edges_from(sub_edges)
G.add_nodes_from(sample_nodes)

# Node colors based on labels (if available)
node_colors = []
for node in G.nodes():
    if node in data.y:
        label = data.y[node].item()
        node_colors.append('red' if label == 1 else 'blue')
    else:
        node_colors.append('gray')

plt.figure(figsize=(10, 8))
pos = nx.spring_layout(G, seed=42)
nx.draw(G, pos, node_color=node_colors, with_labels=False, node_size=50, edge_color='gray', alpha=0.7)
plt.title('Subgraph Visualization: Sample of 100 Nodes\nRed: Fraudulent, Blue: Legitimate')
plt.axis('off')
plt.savefig('conference_plots/subgraph_viz.png', dpi=300, bbox_inches='tight')
plt.show()

print("Subgraph visualization plot saved.")