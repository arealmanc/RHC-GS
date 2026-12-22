#!/usr/bin/env python3
"""
Step 3: Per-cluster degree-aware anchor sampling, UMAP/HDBSCAN clustering, and
reference-free Gate 1 screening.

Requires RAPIDS cuML (GPU) by default, matching the benchmark environment.
"""

import argparse
import json
import os
import time
from collections import Counter
import numpy as np


def compute_cc_stats(n_nodes: int, local_edges: np.ndarray):
    """Compute connected-component summary statistics on a local overlap subgraph."""
    parent = list(range(n_nodes))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in local_edges:
        ru, rv = find(int(u)), find(int(v))
        if ru != rv:
            parent[ru] = rv

    comps = Counter(find(i) for i in range(n_nodes))
    non_trivial = sorted([s for s in comps.values() if s >= 50], reverse=True)
    cc1 = non_trivial[0] / n_nodes if non_trivial else 0.0
    cc2 = non_trivial[1] / n_nodes if len(non_trivial) > 1 else 0.0
    return len(non_trivial), cc1, cc2


def run_step14_gate1(
    clusters_dir: str,
    out_dir: str,
    min_cluster_size: int = 200,
    max_sample: int = 10000,
    sil_thresh: float = 0.45,
    min_second_frac: float = 0.05,
    min_non_iso: int = 500,
    n_repeats: int = 3,
    seed: int = 42,
):
    from cuml.cluster import HDBSCAN
    from cuml.manifold import UMAP
    from cuml.metrics.cluster.silhouette_score import cython_silhouette_score as silhouette_score

    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    meta = []

    c_folders = sorted([d for d in os.listdir(clusters_dir) if d.startswith("c_")])
    for cf in c_folders:
        cid = int(cf[2:])
        cd = os.path.join(clusters_dir, cf)
        with open(os.path.join(cd, "read_ids")) as f:
            rids = [l.strip() for l in f if l.strip()]
        n_nodes = len(rids)
        rid2idx = {r: i for i, r in enumerate(rids)}

        comp = np.genfromtxt(os.path.join(cd, "4mers"), delimiter=",", dtype=np.float32)
        if comp.ndim == 1:
            comp = comp.reshape(1, -1)

        alns_p = os.path.join(cd, "reads.alns")
        edge_list = []
        if os.path.exists(alns_p):
            with open(alns_p) as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) < 2:
                        continue
                    u, v = parts[0], parts[1]
                    if u != v and u in rid2idx and v in rid2idx:
                        edge_list.append((rid2idx[u], rid2idx[v]))
        local_edges = np.array(edge_list, dtype=np.int32) if edge_list else np.zeros((0, 2), dtype=np.int32)

        deg = np.zeros(n_nodes, dtype=np.int32)
        if len(local_edges) > 0:
            np.add.at(deg, local_edges[:, 0], 1)
            np.add.at(deg, local_edges[:, 1], 1)

        n_non_iso = int((deg > 0).sum())
        n_cc, _, _ = compute_cc_stats(n_nodes, local_edges)

        if n_non_iso < min_non_iso or len(local_edges) < min_non_iso:
            print(f"  Cluster {cid:6d} (N={n_nodes:6d}, non_iso={n_non_iso:5d}, E={len(local_edges):6d}): GATE1 REJECT (insufficient edges)")
            meta.append({
                "cid": cid, "n_reads": n_nodes, "n_non_iso": n_non_iso,
                "n_edges": len(local_edges), "n_cc": n_cc,
                "gate1_pass": False, "reason": "insufficient_edges",
            })
            continue

        d_min, d_max = float(deg.min()), float(deg.max())
        d_norm = ((deg - d_min) / (d_max - d_min) / 50.0).astype(np.float32) if d_max > d_min else np.zeros(n_nodes, dtype=np.float32)
        scaled = np.concatenate([comp, d_norm.reshape(-1, 1)], axis=1)

        weights = np.where(deg > 0, 1.0 / np.maximum(deg, 1), 0.0).astype(np.float64)
        weights /= weights.sum()

        max_s = 25000 if n_nodes >= 100000 else max_sample
        sample_size = min(max_s, n_non_iso)
        eff_mcs = max(50, min(min_cluster_size, int(sample_size * 0.02)))

        best_score = -1.0
        best_res = None
        for rep in range(n_repeats):
            rng = np.random.default_rng(seed + rep * 100 + cid % 97)
            s_idx = rng.choice(n_nodes, size=sample_size, replace=False, p=weights)
            try:
                emb = UMAP(random_state=seed + rep).fit_transform(scaled[s_idx])
                cl = np.asarray(HDBSCAN(min_cluster_size=eff_mcs).fit_predict(emb))
                uniq = sorted(set(cl) - {-1})
                if len(uniq) < 2:
                    continue
                valid = cl != -1
                sil = float(silhouette_score(emb[valid], cl[valid]))
                cnts = sorted([int((cl == u).sum()) for u in uniq], reverse=True)
                sec_frac = cnts[1] / valid.sum()
                if sil > best_score:
                    best_score = sil
                    best_res = (s_idx, cl, len(uniq), sil, sec_frac, eff_mcs)
            except Exception as exc:
                print(f"    rep {rep} error on cluster {cid}: {exc}")

        if best_res is None:
            print(f"  Cluster {cid:6d} (N={n_nodes:6d}, E={len(local_edges):6d}): GATE1 REJECT (HDBSCAN <2)")
            meta.append({
                "cid": cid, "n_reads": n_nodes, "n_non_iso": n_non_iso,
                "n_edges": len(local_edges), "n_cc": n_cc,
                "gate1_pass": False, "reason": "single_cluster", "sil": -1.0, "k": 1,
            })
            continue

        s_idx, cl, k_found, sil, sec_frac, _ = best_res
        gate1_pass = (k_found >= 2) and (sil >= sil_thresh) and (sec_frac >= min_second_frac)
        status = "GATE1 PASS" if gate1_pass else "GATE1 REJECT"
        print(f"  Cluster {cid:6d} (N={n_nodes:6d}, E={len(local_edges):6d}, CC={n_cc:3d}): k={k_found:3d}, sil={sil:.3f}, sec={sec_frac:.3f} -> {status}")
        meta.append({
            "cid": cid, "n_reads": n_nodes, "n_non_iso": n_non_iso,
            "n_edges": len(local_edges), "n_cc": n_cc, "k": k_found,
            "sil": round(sil, 4), "sec_frac": round(sec_frac, 4),
            "gate1_pass": bool(gate1_pass),
        })

        if gate1_pass:
            uniq = sorted(set(cl) - {-1})
            remap = {old: new for new, old in enumerate(uniq)}
            read_cluster = np.array([[int(r), remap[int(c)]] for r, c in zip(s_idx, cl) if c != -1], dtype=np.int64)
            np.savez(
                os.path.join(out_dir, f"cluster_{cid}.npz"),
                edges=local_edges,
                scaled=scaled,
                read_cluster=read_cluster,
            )

    with open(os.path.join(out_dir, "gate1_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Done Step 3 (Gate 1) in {time.time() - t0:.1f}s. Passed Gate 1: {sum(m['gate1_pass'] for m in meta)}/{len(meta)}")
    return meta


def main():
    ap = argparse.ArgumentParser(description="RHC-GS Step 3: per-cluster UMAP/HDBSCAN pseudo-labeling and Gate 1.")
    ap.add_argument("--clusters-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-cluster-size", type=int, default=200)
    ap.add_argument("--max-sample", type=int, default=10000)
    ap.add_argument("--sil-thresh", type=float, default=0.45)
    ap.add_argument("--min-second-frac", type=float, default=0.05)
    ap.add_argument("--min-non-iso", type=int, default=500)
    ap.add_argument("--n-repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    run_step14_gate1(
        clusters_dir=args.clusters_dir,
        out_dir=args.out_dir,
        min_cluster_size=args.min_cluster_size,
        max_sample=args.max_sample,
        sil_thresh=args.sil_thresh,
        min_second_frac=args.min_second_frac,
        min_non_iso=args.min_non_iso,
        n_repeats=args.n_repeats,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
