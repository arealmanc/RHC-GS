#!/usr/bin/env python3
"""
Step 4: Per-cluster inductive two-layer GraphSAGE label propagation and
reference-free Gate 2 verification (overlap-graph intra-cluster edge retention
and Newman-Girvan modularity).

When --real-all is omitted, runs without reference labels and saves the complete
refined clustering to <work-dir>/refined_complete_clusters.txt.
When --real-all is supplied, additionally computes unified Selected >threshold
and Complete evaluation metrics.
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch_geometric.loader import NeighborSampler
except ImportError:
    from torch_geometric.data import NeighborSampler
from torch_geometric.nn import SAGEConv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import compute_metrics


class SAGE(torch.nn.Module):
    """Two-layer GraphSAGE node classifier with two fully connected readout layers."""

    def __init__(self, in_channels: int, out_channels: int, num_layers: int, device: torch.device):
        super().__init__()
        self.num_layers = num_layers
        hidden_channels = max((in_channels + out_channels) // 2, 64)
        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        self.fc1 = torch.nn.Linear(hidden_channels, hidden_channels)
        self.fc2 = torch.nn.Linear(hidden_channels, out_channels)
        self.device = device
        self.to(device)

    def forward(self, x, adjs):
        for i, (edge_index, _, size) in enumerate(adjs):
            x_target = x[:size[1]]
            x = self.convs[i]((x, x_target), edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=0.2, training=self.training)
        x = self.fc1(x)
        x = F.relu(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.fc2(x)
        return x.log_softmax(dim=-1)

    @torch.no_grad()
    def inference(self, x_all, subgraph_loader):
        idx = []
        for i in range(self.num_layers):
            xs = []
            for batch_size, n_id, adj in subgraph_loader:
                if i == 0:
                    idx.extend(n_id[:batch_size].tolist())
                edge_index, _, size = adj.to(self.device)
                x = x_all[n_id].to(self.device)
                x_target = x[:size[1]]
                x = self.convs[i]((x, x_target), edge_index)
                x = F.relu(x)
                xs.append(x)
            x_all = torch.cat(xs, dim=0)
        x = self.fc1(x_all)
        x = F.relu(x)
        x = self.fc2(x)
        return np.array(idx, dtype=np.int64), x.cpu().numpy()


class MLPClassifier(nn.Module):
    """Depth- and width-matched four-layer feedforward MLP (optional fast Step 4 mode for noisy ONT)."""

    def __init__(self, in_channels: int, out_channels: int, device: torch.device):
        super().__init__()
        hidden = max((in_channels + out_channels) // 2, 64)
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, out_channels),
        )
        self.device = device
        self.to(device)

    def forward(self, x):
        return self.net(x).log_softmax(dim=-1)


def compute_graph_gate2(edges: np.ndarray, pred_labels: np.ndarray):
    """Compute reference-free intra-cluster edge fraction and Newman-Girvan modularity Q."""
    if len(edges) == 0:
        return 0.0, 0.0, 1
    u = edges[:, 0]
    v = edges[:, 1]
    lu = pred_labels[u]
    lv = pred_labels[v]
    m = float(len(edges))
    intra_ratio = float((lu == lv).mean())

    uniq = np.unique(pred_labels)
    if len(uniq) < 2:
        return intra_ratio, 0.0, int(len(uniq))

    q = 0.0
    for c in uniq:
        in_u = (lu == c)
        in_v = (lv == c)
        e_cc = float((in_u & in_v).sum())
        a_c = float(in_u.sum() + in_v.sum())
        q += (e_cc / m) - (a_c / (2.0 * m)) ** 2
    return intra_ratio, float(q), int(len(uniq))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser(description="RHC-GS Step 4: per-cluster GraphSAGE propagation and Gate 2.")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--clusters-dir", default=None)
    ap.add_argument("--pred-all", required=True, help="Initial complete clustering (read_id cluster_id).")
    ap.add_argument("--real-all", default=None, help="Optional ground-truth gene labels for benchmarking.")
    ap.add_argument("--skip-save-clusters", action="store_true")
    ap.add_argument("--threshold", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--intra-thresh", type=float, default=0.90)
    ap.add_argument("--mod-thresh", type=float, default=0.30)
    ap.add_argument("--min-sec-final", type=float, default=0.03)
    ap.add_argument("--min-conn-frac", type=float, default=0.0, help="Optional minimum connected-node fraction in Gate 2 (default: 0.0).")
    ap.add_argument("--classifier", choices=["graphsage", "mlp"], default="graphsage", help="Step 4 inductive classifier: graphsage (default) or mlp (fast option for noisy ONT).")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    with open(os.path.join(args.work_dir, "gate1_meta.json")) as f:
        meta = json.load(f)
    clusters_dir = args.clusters_dir if args.clusters_dir else os.path.join(args.work_dir, "clusters")

    pr_all = pd.read_csv(args.pred_all, sep=r"\s+", header=None, names=["read", "p"])
    pr_ref = pr_all["p"].copy()
    next_cid = int(pr_all["p"].max()) + 10000

    accepted_splits = 0
    gate2_logs = []

    for rec in meta:
        cid = rec["cid"]
        if not rec.get("gate1_pass", False):
            gate2_logs.append({**rec, "gate2_pass": False, "intra_ratio": None, "modularity": None})
            continue

        set_seed(args.seed + cid % 997)
        d = np.load(os.path.join(args.work_dir, f"cluster_{cid}.npz"))
        edges = d["edges"]
        scaled = d["scaled"]
        read_cluster = d["read_cluster"]
        with open(os.path.join(clusters_dir, f"c_{cid}", "read_ids")) as f:
            sub_rids = [l.strip() for l in f if l.strip()]

        if len(edges) > 0:
            bi_edges = np.concatenate([edges, edges[:, ::-1]], axis=0)
            edge_index = torch.tensor(bi_edges, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)

        x = torch.tensor(scaled, dtype=torch.float32)
        train_idx = torch.tensor(read_cluster[:, 0], dtype=torch.long)
        y = torch.full((len(scaled),), -1, dtype=torch.long)
        y[train_idx] = torch.tensor(read_cluster[:, 1], dtype=torch.long)
        no_classes = int(len(np.unique(read_cluster[:, 1])))
        batch_size = min(256, max(16, len(train_idx) // 10))

        if args.classifier == "mlp":
            x_dev = x.to(device)
            t_idx_dev = train_idx.to(device)
            y_tr_dev = torch.tensor(read_cluster[:, 1], dtype=torch.long, device=device)
            model = MLPClassifier(x.shape[1], no_classes, device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            model.train()
            for _ in range(args.epochs):
                perm = torch.randperm(len(t_idx_dev), device=device)
                for i_b in range(0, len(t_idx_dev), batch_size):
                    sel = perm[i_b:i_b + batch_size]
                    optimizer.zero_grad()
                    out = model(x_dev[t_idx_dev[sel]])
                    loss = F.nll_loss(out, y_tr_dev[sel])
                    loss.backward()
                    optimizer.step()
            model.eval()
            with torch.no_grad():
                preds = model(x_dev).argmax(dim=-1).cpu().numpy().astype(np.int64)
        else:
            train_loader = NeighborSampler(
                edge_index, node_idx=train_idx, sizes=[25, 25],
                batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0,
            )
            subgraph_loader = NeighborSampler(
                edge_index, node_idx=None, sizes=[50],
                batch_size=8192, shuffle=False, num_workers=0,
            )

            model = SAGE(x.shape[1], no_classes, 2, device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            x_dev, y_dev = x.to(device), y.to(device)

            model.train()
            for _ in range(args.epochs):
                for bs, n_id, adjs in train_loader:
                    adjs = [adj.to(device) for adj in adjs]
                    optimizer.zero_grad()
                    out = model(x_dev[n_id], adjs)
                    loss = F.nll_loss(out, y_dev[n_id[:bs]])
                    loss.backward()
                    optimizer.step()

            model.eval()
            order_idx, logits = model.inference(x, subgraph_loader)
            preds = np.zeros(len(scaled), dtype=np.int64)
            preds[order_idx] = logits.argmax(axis=1)

        intra_ratio, modularity, n_out_k = compute_graph_gate2(edges, preds)
        cnts = sorted([int((preds == c).sum()) for c in np.unique(preds)], reverse=True)
        sec_final = cnts[1] / len(preds) if len(cnts) > 1 else 0.0
        conn_frac = rec["n_non_iso"] / rec["n_reads"] if rec.get("n_reads", 0) > 0 else 0.0
        gate2_pass = (
            (n_out_k >= 2)
            and (sec_final >= args.min_sec_final)
            and (intra_ratio >= args.intra_thresh)
            and (modularity >= args.mod_thresh)
            and (conn_frac >= args.min_conn_frac)
        )
        status = "ACCEPT SPLIT" if gate2_pass else "REJECT (KEEP INTACT)"
        print(f"  Cluster {cid:6d} (N={len(scaled):6d}): k_out={n_out_k:3d}, sec={sec_final:.3f}, intra_E={intra_ratio:.3f}, Q={modularity:.3f} -> {status}")

        gate2_logs.append({
            **rec,
            "k_out": int(n_out_k),
            "sec_final": round(sec_final, 4),
            "intra_ratio": round(intra_ratio, 4),
            "modularity": round(modularity, 4),
            "gate2_pass": bool(gate2_pass),
        })

        if gate2_pass:
            accepted_splits += 1
            new_map = {r: int(p) + next_cid for r, p in zip(sub_rids, preds)}
            next_cid += n_out_k + 10
            mask_in = pr_all["read"].isin(new_map)
            pr_ref[mask_in] = pr_all.loc[mask_in, "read"].map(new_map)

    if not args.skip_save_clusters:
        out_clusters = os.path.join(args.work_dir, "refined_complete_clusters.txt")
        pd.DataFrame({"read": pr_all["read"], "p": pr_ref}).to_csv(
            out_clusters, sep=" ", index=False, header=False
        )

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    summary = {
        "accepted_splits": accepted_splits,
        "total_large_clusters": len(meta),
        "elapsed_step5_sec": round(time.time() - t0, 2),
        "peak_vram_mb": peak_vram_mb,
        "gate2_logs": gate2_logs,
    }

    if args.real_all:
        gt_all = pd.read_csv(args.real_all, sep=r"\s+", header=None, names=["read", "t"])
        c_cnt = pr_all[pr_all["p"] != -1]["p"].value_counts()
        big_c = set(c_cnt[c_cnt > args.threshold].index)
        mask_sub = pr_all["p"].isin(big_c) & (gt_all["t"] != -1)
        mask_all = gt_all["t"] != -1

        m_sub_base = compute_metrics(gt_all.loc[mask_sub, "t"], pr_all.loc[mask_sub, "p"])
        m_sub_ref = compute_metrics(gt_all.loc[mask_sub, "t"], pr_ref.loc[mask_sub])
        m_all_base = compute_metrics(gt_all.loc[mask_all, "t"], pr_all.loc[mask_all, "p"])
        m_all_ref = compute_metrics(gt_all.loc[mask_all, "t"], pr_ref.loc[mask_all])

        print(f"\n=== SUMMARY (elapsed={time.time()-t0:.1f}s, accepted splits={accepted_splits}/{len(meta)}) ===")
        for tag, m in [
            ("SUBSET  Baseline", m_sub_base),
            ("SUBSET  RHC-GS",   m_sub_ref),
            ("COMPLETE Baseline", m_all_base),
            ("COMPLETE RHC-GS",   m_all_ref),
        ]:
            print(
                f"  {tag:18s}: C={m['C-score']:5.2f} VM={m['VM']:5.2f} ARI={m['ARI']:5.2f} "
                f"FMI={m['FMI']:5.2f} P={m['Precision']:5.2f} R={m['Recall']:5.2f} "
                f"F1={m['F1-score']:5.2f} (#clst={m['N_pred_clusters']})"
            )

        summary["metrics"] = {
            "subset_baseline": m_sub_base,
            "subset_gated_rhc": m_sub_ref,
            "complete_baseline": m_all_base,
            "complete_gated_rhc": m_all_ref,
        }

    with open(os.path.join(args.work_dir, "gated_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
