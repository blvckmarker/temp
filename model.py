#!/usr/bin/env python3
# heavy_linemvgnn_fixed.py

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
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, precision_recall_curve

# try import torch_scatter, else fallback
try:
    from torch_scatter import scatter_add, scatter_mean
    HAS_TORCH_SCATTER = True
except Exception:
    HAS_TORCH_SCATTER = False
    def scatter_add(src, index, dim=0, dim_size=None):
        if dim != 0:
            raise NotImplementedError("fallback scatter_add поддерживает только dim=0")
        if index.numel() == 0:
            if dim_size is None:
                return torch.zeros((0, src.size(1)), device=src.device, dtype=src.dtype)
        if dim_size is None:
            dim_size = int(index.max().item()) + 1
        out = torch.zeros((dim_size, src.size(1)), dtype=src.dtype, device=src.device)
        out.index_add_(0, index, src)
        return out

    def scatter_mean(src, index, dim=0, dim_size=None):
        if dim != 0:
            raise NotImplementedError("fallback scatter_mean поддерживает только dim=0")
        if index.numel() == 0:
            if dim_size is None:
                return torch.zeros((0, src.size(1)), device=src.device, dtype=src.dtype)
        if dim_size is None:
            dim_size = int(index.max().item()) + 1
        out = torch.zeros((dim_size, src.size(1)), dtype=src.dtype, device=src.device)
        out.index_add_(0, index, src)
        counts = torch.zeros((dim_size,), dtype=src.dtype, device=src.device)
        ones = torch.ones((src.size(0),), dtype=src.dtype, device=src.device)
        counts.index_add_(0, index, ones)
        counts = counts.clamp(min=1.0)
        out = out / counts.unsqueeze(1)
        return out

# utils
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def compute_metrics_safe_np(logits_np, labels_np):
    """
    logits_np: numpy array shape (N, C) or (N,)
    labels_np: numpy array shape (N,)
    """
    if logits_np.ndim == 1:
        probs = logits_np
        preds = (probs > 0.5).astype(int)
    else:
        if logits_np.shape[1] == 2:
            ex = np.exp(logits_np - logits_np.max(axis=1, keepdims=True))
            probs = ex[:,1] / ex.sum(axis=1, keepdims=True).squeeze()
            preds = np.argmax(logits_np, axis=1)
        else:
            ex = np.exp(logits_np - logits_np.max(axis=1, keepdims=True))
            probs = ex / ex.sum(axis=1, keepdims=True)
            preds = np.argmax(logits_np, axis=1)

    uniq = np.unique(labels_np)
    auc = float('nan')
    try:
        if logits_np.ndim == 1:
            if len(uniq) > 1:
                auc = roc_auc_score(labels_np, probs)
        else:
            if logits_np.shape[1] == 2:
                if len(uniq) > 1:
                    auc = roc_auc_score(labels_np, probs)
            else:
                if len(uniq) > 1:
                    auc = roc_auc_score(labels_np, probs, multi_class='ovr')
    except Exception:
        auc = float('nan')

    avg = 'binary' if len(uniq) == 2 else 'macro'
    f1 = f1_score(labels_np, preds, average=avg, zero_division=0)
    prec = precision_score(labels_np, preds, average=avg, zero_division=0)
    rec = recall_score(labels_np, preds, average=avg, zero_division=0)
    return auc, f1, prec, rec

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

# Lightweight MVGNN-like conv (uses SAGE as default, optional GAT available)
try:
    from torch_geometric.nn import GATConv, SAGEConv
except Exception:
    # fallback stubs (should not happen if PyG installed)
    raise RuntimeError("torch_geometric.nn not available - install torch-geometric")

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

# focal loss helper
def focal_loss_torch(logits, labels, gamma=2.0, alpha=None):
    ce = F.cross_entropy(logits, labels, reduction='none')
    p_t = torch.exp(-ce)
    loss = ((1 - p_t) ** gamma) * ce
    if alpha is not None:
        at = alpha[labels].to(logits.device)
        loss = at * loss
    return loss.mean()

# ---- training functions ----
def train_epoch_fullbatch(model, data, line_data, optimizer, criterion, device, use_focal=False, scaler=None):
    model.train()
    optimizer.zero_grad()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    if scaler is not None:
        from torch.amp import autocast
        with autocast('cuda'):
            logits = model(data, line_data)
            labels = data.y.view(-1).long().to(device)
            mask = data.train_mask
            if use_focal:
                loss = focal_loss_torch(logits[mask], labels[mask])
            else:
                loss = criterion(logits[mask], labels[mask])
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        logits = model(data, line_data)
        labels = data.y.view(-1).long().to(device)
        mask = data.train_mask
        if use_focal:
            loss = focal_loss_torch(logits[mask], labels[mask])
        else:
            loss = criterion(logits[mask], labels[mask])
        loss.backward()
        optimizer.step()
    return loss.item()

def evaluate_fullbatch(model, data, line_data, mask, device, scaler=None):
    model.eval()
    with torch.no_grad():
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        if scaler is not None:
            from torch.amp import autocast
            with autocast('cuda'):
                logits = model(data, line_data)
        else:
            logits = model(data, line_data)
        logits = logits[mask].detach().cpu().numpy()
        labels = data.y.view(-1).cpu().numpy()[mask.cpu().numpy()]
        return compute_metrics_safe_np(logits, labels)

def train_epoch_minibatch(model, full_data, line_data, train_loader, optimizer, criterion, device,
                          use_focal=False, scaler=None):
    """
    Mini-batch training using NeighborLoader.
    Strategy:
    - compute edge embeddings inside batch from batch.edge_index and batch.x
    - aggregate edge embeddings to target nodes inside batch
    - run node layers on batch subgraph
    - compute loss for those batch nodes that are in global train_mask (use batch.n_id)
    """
    model.train()
    total_loss = 0.0
    total_examples = 0
    train_mask_global = full_data.train_mask.to(device)

    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        # prepare edge features for batch
        if getattr(batch, 'edge_attr', None) is not None:
            e_in = batch.edge_attr
        else:
            if batch.edge_index.numel() == 0:
                e_in = torch.zeros((0, model.node_proj.in_features * 2), device=device)
            else:
                src = batch.edge_index[0]
                dst = batch.edge_index[1]
                e_in = torch.cat([batch.x[src], batch.x[dst]], dim=1)

        # edge encoding
        if getattr(model, 'use_edge_encoder', False):
            if scaler is not None:
                from torch.amp import autocast
                with autocast('cuda'):
                    e_emb = model.edge_encoder(e_in)
            else:
                e_emb = model.edge_encoder(e_in)
        else:
            e_emb = F.relu(model.edge_proj(e_in)) if hasattr(model, 'edge_proj') else e_in.new_zeros((e_in.size(0), model.hidden))

        # aggregate e_emb to target nodes in batch
        if e_emb.size(0) > 0:
            target = batch.edge_index[1]
            agg = scatter_mean(e_emb, target, dim=0, dim_size=batch.x.size(0))
        else:
            agg = torch.zeros((batch.x.size(0), model.hidden), device=device)

        # node input projection and add agg
        if scaler is not None:
            from torch.amp import autocast
            with autocast('cuda'):
                h = F.relu(model.node_proj(batch.x))
                h = h + agg
                # run node layers
                for i, layer in enumerate(model.node_layers):
                    if model.use_checkpoint and h.device.type == 'cuda':
                        h = torch.utils.checkpoint.checkpoint(lambda _h, li=i: layer(_h, batch.edge_index), h)
                    else:
                        h = layer(h, batch.edge_index)
                    h = model.norms_node[i](h)
                logits_batch = model.classifier(model.dropout(h))
        else:
            h = F.relu(model.node_proj(batch.x))
            h = h + agg
            for i, layer in enumerate(model.node_layers):
                if model.use_checkpoint and h.device.type == 'cuda':
                    h = torch.utils.checkpoint.checkpoint(lambda _h, li=i: layer(_h, batch.edge_index), h)
                else:
                    h = layer(h, batch.edge_index)
                h = model.norms_node[i](h)
            logits_batch = model.classifier(model.dropout(h))

        # compute loss on nodes that are in global train_mask
        n_id = batch.n_id.to(device)  # global node ids
        train_mask_local = train_mask_global[n_id]
        if train_mask_local.sum().item() == 0:
            continue

        labels_local = batch.y.view(-1).long().to(device)
        if use_focal:
            loss = focal_loss_torch(logits_batch[train_mask_local], labels_local[train_mask_local])
        else:
            loss = criterion(logits_batch[train_mask_local], labels_local[train_mask_local])

        # backward with scaler if available
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * int(train_mask_local.sum().item())
        total_examples += int(train_mask_local.sum().item())

    avg_loss = total_loss / max(1, total_examples)
    return avg_loss

# ---- data loader and main ----
def load_elliptic(data_root='data/Elliptic', normalize=True):
    print("Loading Elliptic dataset...")
    dataset = EllipticBitcoinDataset(root=data_root)
    data = dataset[0]
    data.edge_index = to_undirected(data.edge_index)
    # if edge_attr missing, will be constructed later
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

def main(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    print("Device:", device)

    data = load_elliptic(args.data_root)
    # remap unknown label 2 -> -1 (exclude unknown)
    data = data.clone()
    if (data.y == 2).any():
        cnt = int((data.y == 2).sum().item())
        print("Remap label 2 -> -1 (exclude unknown) count:", cnt)
        data.y[data.y == 2] = -1
    else:
        print("No label 2 found.")

    # normalize node features if requested
    if args.normalize and getattr(data, 'x', None) is not None:
        X = data.x.cpu().numpy()
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        data.x = torch.tensor(Xs, dtype=torch.float)
        print("Node features normalized.")

    # build line graph
    lg = LineGraph(force_directed=True)
    line_data = lg(data)
    # ensure line_data.x exists
    line_data = ensure_line_data_x(data, line_data)

    # stratified split among labeled nodes if requested
    y_all = data.y.view(-1).long()
    labeled_mask = (y_all >= 0).cpu().numpy()
    labeled_idx = np.where(labeled_mask)[0]
    if labeled_idx.size == 0:
        raise RuntimeError("No labeled nodes in dataset after remap.")
    if args.stratified:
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
    else:
        # fallback simple split
        labeled = (y_all >= 0).nonzero(as_tuple=False).view(-1)
        perm = torch.randperm(labeled.size(0))
        n = labeled.size(0)
        n_train = int(0.6 * n)
        n_val = int(0.2 * n)
        train_idx = labeled[perm[:n_train]]
        val_idx = labeled[perm[n_train:n_train+n_val]]
        test_idx = labeled[perm[n_train+n_val:]]
        train_mask = torch.zeros(y_all.size(0), dtype=torch.bool)
        val_mask = torch.zeros_like(train_mask)
        test_mask = torch.zeros_like(train_mask)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True
        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask

    print("Nodes:", data.num_nodes, "Edges:", data.edge_index.size(1))
    print("Train/Val/Test sizes:", int(data.train_mask.sum().item()), int(data.val_mask.sum().item()), int(data.test_mask.sum().item()))

    # prepare device tensors
    data = data.to(device)
    line_data = line_data.to(device)

    node_in = data.x.size(1)
    edge_in = line_data.x.size(1) if getattr(line_data, 'x', None) is not None else (node_in * 2)
    num_classes = int(data.y[data.y >= 0].max().item()) + 1
    print("node_in", node_in, "edge_in", edge_in, "num_classes", num_classes)

    # model
    # default: keep GAT off for memory, unless user explicitly sets use_gat True
    model = HeavyLineMVGNN(node_in=node_in, edge_in=edge_in, hidden=args.hidden,
                           num_layers=args.layers, num_classes=num_classes,
                           use_gat=args.use_gat, heads=args.heads, dropout=args.dropout,
                           use_edge_encoder=args.use_edge_encoder, use_checkpoint=args.use_checkpoint).to(device)

    # compute class weights (length = num_classes)
    train_labels = data.y[data.train_mask].cpu().numpy()
    unique, counts = np.unique(train_labels, return_counts=True)
    class_weight = torch.ones(num_classes, dtype=torch.float, device=device)
    if len(unique) > 0:
        total = counts.sum()
        for u, c in zip(unique, counts):
            class_weight[int(u)] = float(total) / float(c)
    class_weight = class_weight / class_weight.mean()
    print("class_weight:", class_weight.cpu().numpy())

    criterion = nn.CrossEntropyLoss(weight=class_weight)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    # scaler (AMP) only on CUDA
    scaler = None
    if device.type == 'cuda':
        try:
            from torch.amp import GradScaler
            scaler = GradScaler()
        except Exception:
            scaler = None

    # optionally create NeighborLoader for minibatch training
    train_loader = None
    if args.use_minibatch:
        num_neighbors = args.num_neighbors if hasattr(args, 'num_neighbors') else [20, 10]
        train_loader = NeighborLoader(data.cpu(), num_neighbors=num_neighbors,
                                      input_nodes=data.train_mask.cpu(), batch_size=args.batch_size, shuffle=True)
        # keep loader on CPU, we'll move batches to device inside train loop

    best_val_auc = -1.0
    best_epoch = -1
    wait = 0

    # training loop
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if args.use_minibatch and train_loader is not None:
            # use minibatch training
            train_loss = train_epoch_minibatch(model, data, line_data, train_loader, optimizer,
                                              criterion, device, use_focal=args.use_focal, scaler=scaler)
        else:
            train_loss = train_epoch_fullbatch(model, data, line_data, optimizer,
                                               criterion, device, use_focal=args.use_focal, scaler=scaler)

        val_auc, val_f1, val_prec, val_rec = evaluate_fullbatch(model, data, line_data, data.val_mask, device, scaler=scaler)
        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{args.epochs} | loss {train_loss:.4f} | val_auc {val_auc:.4f} | val_f1 {val_f1:.4f} | time {elapsed:.1f}s")

        scheduler.step()

        # выбираем метрику для мониторинга
        if args.monitor == 'auc':
            cur_metric = val_auc
        else:
            cur_metric = val_f1

        # проверка nan
        is_better = (cur_metric == cur_metric) and (cur_metric > best_val_auc + args.min_delta)

        if is_better:
            best_val_auc = cur_metric  # здесь best_val_auc хранит лучшее значение выбранной метрики
            best_epoch = epoch
            wait = 0
            torch.save({'model_state': model.state_dict(), 'epoch': epoch, 'val_metric': cur_metric}, args.ckpt)
            print(f"Saved best checkpoint. epoch={epoch}, {args.monitor}={cur_metric:.6f}")
        else:
            wait += 1
            if wait >= args.patience:
                print(f"Early stopping (no improvement in {args.patience} epochs). Best {args.monitor}={best_val_auc:.6f} at epoch {best_epoch}")
                break

    # load best
    if os.path.exists(args.ckpt):
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state'])
        print("Loaded checkpoint from epoch", ckpt.get('epoch', None), "val_auc", ckpt.get('val_auc', None))

    # test
    model.eval()
    with torch.no_grad():
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        logits = model(data, line_data)
        logits_np = logits[data.test_mask].cpu().numpy()
        labels_np = data.y.view(-1).cpu().numpy()[data.test_mask.cpu().numpy()]
        test_auc, test_f1, test_prec, test_rec = compute_metrics_safe_np(logits_np, labels_np)
    print("TEST | AUC: {:.4f} | F1: {:.4f} | Prec: {:.4f} | Rec: {:.4f}".format(test_auc, test_f1, test_prec, test_rec))
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, default='data/Elliptic')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--batch-size', type=int, default=4096)
    parser.add_argument('--use-minibatch', action='store_true')
    parser.add_argument('--use-gat', action='store_true', help='включить GAT (по умолчанию выключен ради памяти)')
    parser.add_argument('--use-edge-encoder', action='store_true', default=True)
    parser.add_argument('--use-focal', action='store_true')
    parser.add_argument('--normalize', action='store_true', default=True)
    parser.add_argument('--stratified', action='store_true', default=True)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--ckpt', type=str, default='heavy_best.pth')
    parser.add_argument('--heads', type=int, default=1)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--force-cpu', action='store_true')
    parser.add_argument('--use-checkpoint', action='store_true', dest='use_checkpoint', help='включить gradient checkpointing')
    parser.add_argument('--num-neighbors', nargs='+', type=int, default=[20,10])
    parser.add_argument('--min-delta', type=float, default=1e-4,
                    help='минимальное улучшение метрики, считающееся значимым для ранней остановки')
    parser.add_argument('--monitor', type=str, choices=['auc','f1'], default='auc',
                    help='какую метрику мониторить для ранней остановки и чекпойнтов')
    args = parser.parse_args()

    # safety defaults: выключаем GAT по умолчанию (включаем только явным флагом)
    if not hasattr(args, 'use_gat') or not args.use_gat:
        args.use_gat = False

    model = main(args)