#!/usr/bin/env python3
"""
Unified global clustering evaluation for RHC-GS.

Evaluates unrefined and refined clusterings on identical mapped read sets under
two explicit scopes:
  1. Selected >threshold clusters (mapped reads in initial predicted clusters > threshold)
  2. Complete dataset (all mapped reads after substituting refined sub-clusters)

Metric definitions:
  - ARI and FMI are computed globally over unordered read pairs.
  - Precision, Recall, and F1-score are computed globally over individual reads
    from the gene-by-cluster contingency matrix M = [M_ij]:
      Precision = (1/N) * sum_j max_i M_ij
      Recall    = (1/N) * sum_i max_j M_ij
      F1-score  = 2 * Precision * Recall / (Precision + Recall)
  - C-score (completeness), VM (V-measure, beta=1), and arithmetic-mean NMI are
    computed globally across all evaluated mapped reads.
"""

import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    fowlkes_mallows_score,
    homogeneity_score,
    normalized_mutual_info_score,
    v_measure_score,
)


def compute_metrics(true_labels, pred_labels) -> dict:
    """Compute global clustering accuracy metrics (percentages).

    Mapped reads left unclustered or quality-filtered by an upstream tool
    (pred_labels == -1) are assigned unique singleton cluster IDs rather than
    pooled into a single shared cluster, preserving fixed complete-dataset
    denominators without inflating false-positive read pairs or Recall.
    """
    true_labels = np.asarray(true_labels)
    pred_labels = np.asarray(pred_labels).copy()
    if len(true_labels) != len(pred_labels):
        raise ValueError(f"Label lengths do not match: {len(true_labels)} vs {len(pred_labels)}")
    if len(true_labels) == 0:
        raise ValueError("Cannot compute metrics on an empty label array.")

    uncl = (pred_labels == -1)
    if uncl.any():
        max_id = int(pred_labels[~uncl].max()) if (~uncl).any() else 0
        pred_labels[uncl] = np.arange(max_id + 1, max_id + 1 + int(uncl.sum()), dtype=pred_labels.dtype)

    _, t_idx = np.unique(true_labels, return_inverse=True)
    _, p_idx = np.unique(pred_labels, return_inverse=True)

    df = pd.DataFrame({"t": t_idx, "p": p_idx})
    ct = df.groupby(["t", "p"]).size()
    col_max_sum = ct.groupby("p").max().sum()
    row_max_sum = ct.groupby("t").max().sum()
    tot = len(true_labels)

    precision = col_max_sum / tot
    recall = row_max_sum / tot
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "N_reads": int(tot),
        "N_true_genes": int(len(np.unique(t_idx))),
        "N_pred_clusters": int(len(np.unique(p_idx))),
        "H-score": float(homogeneity_score(t_idx, p_idx) * 100.0),
        "C-score": float(completeness_score(t_idx, p_idx) * 100.0),
        "VM": float(v_measure_score(t_idx, p_idx) * 100.0),
        "ARI": float(adjusted_rand_score(t_idx, p_idx) * 100.0),
        "FMI": float(fowlkes_mallows_score(t_idx, p_idx) * 100.0),
        "NMI": float(normalized_mutual_info_score(t_idx, p_idx) * 100.0),
        "Precision": float(precision * 100.0),
        "Recall": float(recall * 100.0),
        "F1-score": float(f1 * 100.0),
    }


def evaluate_pair(real_file: str, baseline_file: str, refined_file: str = None, threshold: int = 5000) -> dict:
    """Evaluate baseline (and optionally refined) clusterings on identical read sets."""
    gt = pd.read_csv(real_file, sep=r"\s+", header=None, names=["read", "t"])
    base = pd.read_csv(baseline_file, sep=r"\s+", header=None, names=["read", "p"])

    merged = gt.merge(base, on="read", how="inner")
    if len(merged) != len(gt):
        raise ValueError(f"Read ID alignment mismatch between {real_file} ({len(gt)}) and {baseline_file} ({len(base)}).")

    c_counts = merged[merged["p"] != -1]["p"].value_counts()
    big_cids = set(c_counts[c_counts > threshold].index)
    mask_sub = merged["p"].isin(big_cids) & (merged["t"] != -1)
    mask_all = merged["t"] != -1

    out = {
        "complete_baseline": compute_metrics(merged.loc[mask_all, "t"], merged.loc[mask_all, "p"]),
    }
    if mask_sub.any():
        out["subset_baseline"] = compute_metrics(merged.loc[mask_sub, "t"], merged.loc[mask_sub, "p"])

    if refined_file is not None:
        ref = pd.read_csv(refined_file, sep=r"\s+", header=None, names=["read", "p_ref"])
        merged = merged.merge(ref, on="read", how="inner")
        if len(merged) != len(gt):
            raise ValueError(f"Read ID alignment mismatch with refined file {refined_file}.")
        out["complete_refined"] = compute_metrics(merged.loc[mask_all, "t"], merged.loc[mask_all, "p_ref"])
        if mask_sub.any():
            out["subset_refined"] = compute_metrics(merged.loc[mask_sub, "t"], merged.loc[mask_sub, "p_ref"])
    return out


def main():
    ap = argparse.ArgumentParser(description="Unified global clustering evaluator for RHC-GS.")
    ap.add_argument("--real", required=True, help="Ground-truth gene labels file (two columns: read_id gene_id; -1 for unmapped).")
    ap.add_argument("--baseline", required=True, help="Initial unrefined clustering file (two columns: read_id cluster_id).")
    ap.add_argument("--refined", default=None, help="Optional RHC-GS refined complete clustering file.")
    ap.add_argument("--threshold", type=int, default=5000, help="Large-cluster read count cutoff (default: 5000).")
    ap.add_argument("--out-json", default=None, help="Optional output JSON path.")
    args = ap.parse_args()

    res = evaluate_pair(args.real, args.baseline, args.refined, threshold=args.threshold)
    for scope, m in res.items():
        print(
            f"{scope:18s}: C={m['C-score']:6.2f} VM={m['VM']:6.2f} ARI={m['ARI']:6.2f} "
            f"FMI={m['FMI']:6.2f} P={m['Precision']:6.2f} R={m['Recall']:6.2f} "
            f"F1={m['F1-score']:6.2f} (N={m['N_reads']}, clusters={m['N_pred_clusters']})"
        )
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
