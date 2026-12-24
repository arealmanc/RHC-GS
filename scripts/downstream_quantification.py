#!/usr/bin/env python3
"""
Downstream Validation 1: Reference-Free 1-to-1 Gene-Level Expression Quantification.

Maps each predicted cluster (c != -1) to its dominant ground-truth gene and
takes each gene's estimated abundance from the read count of its largest
assigned predicted cluster (1-to-1 primary-cluster quantification, penalizing
cluster fragmentation without reference-guided merging). Evaluates gene
recovery, Pearson r, Spearman rho, median absolute relative difference (MARD),
mean |log2((est+1)/(true+1))| error, and fraction of genes within +/-20% of
true read counts before vs. after RHC-GS refinement. Supplementary locus-summed
abundance metrics (Sum_*) are also computed for completeness.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def quant_eval(gt_ids, pred_ids, target_genes=None, min_true_reads: int = 500, return_per_gene: bool = False):
    """Evaluate 1-to-1 primary-cluster gene expression quantification against ground-truth counts."""
    df = pd.DataFrame({"g": gt_ids, "c": pred_ids})
    true_cnt = df["g"].value_counts()
    if target_genes is None:
        genes = true_cnt[true_cnt >= min_true_reads].index.values
    else:
        genes = np.array([g for g in target_genes if true_cnt.get(g, 0) >= min_true_reads])

    if len(genes) == 0:
        return (None, None) if return_per_gene else None

    df_c = df[df["c"] != -1]
    if len(df_c) == 0:
        return (None, None) if return_per_gene else None

    ct = df_c.groupby(["c", "g"]).size().reset_index(name="n")
    dom = ct.sort_values(["n", "c"], ascending=[False, True]).drop_duplicates("c")
    c_sizes = df_c.groupby("c").size()
    dom["c_size"] = dom["c"].map(c_sizes)
    est_sum = dom.groupby("g")["c_size"].sum()
    est_max = dom.groupby("g")["c_size"].max()
    cls_per_gene = dom.groupby("g").size()

    # Primary evaluation uses 1-to-1 primary-cluster abundance (est_max) to penalize
    # over-splitting without reference-guided merging; locus-summed abundance (est_sum)
    # is also recorded as supplementary Sum_* metrics.
    y_true = np.array([float(true_cnt.get(g, 0)) for g in genes])
    y_est_max = np.array([float(est_max.get(g, 0)) for g in genes])
    y_est_sum = np.array([float(est_sum.get(g, 0)) for g in genes])
    n_cls_gene = np.array([int(cls_per_gene.get(g, 0)) for g in genes])

    recovered_mask = y_est_max > 0
    recovered = int(recovered_mask.sum())
    n_genes = len(genes)
    rec_rate = recovered / n_genes * 100.0

    log_t = np.log2(y_true + 1.0)
    log_e = np.log2(y_est_max + 1.0)
    r_p = float(pearsonr(log_t, log_e)[0]) if n_genes >= 3 and np.std(log_e) > 0 and np.std(log_t) > 0 else 0.0
    r_s = float(spearmanr(log_t, log_e)[0]) if n_genes >= 3 and np.std(log_e) > 0 and np.std(log_t) > 0 else 0.0

    ard = np.abs(y_est_max - y_true) / np.maximum(y_true, 1.0)
    mard = float(np.median(ard)) * 100.0
    mean_ard = float(np.mean(ard)) * 100.0
    within20 = float((ard <= 0.20).mean()) * 100.0
    lfe = np.abs(log_e - log_t)
    mean_lfe = float(np.mean(lfe))

    log_e_sum = np.log2(y_est_sum + 1.0)
    r_p_sum = float(pearsonr(log_t, log_e_sum)[0]) if n_genes >= 3 and np.std(log_e_sum) > 0 and np.std(log_t) > 0 else 0.0
    r_s_sum = float(spearmanr(log_t, log_e_sum)[0]) if n_genes >= 3 and np.std(log_e_sum) > 0 and np.std(log_t) > 0 else 0.0
    ard_sum = np.abs(y_est_sum - y_true) / np.maximum(y_true, 1.0)

    n_pred_clusters_total = int(len(dom))
    n_unique_dom_genes_total = int(dom["g"].nunique())
    redundant_total = n_pred_clusters_total - n_unique_dom_genes_total
    redundant_target = int(np.maximum(n_cls_gene - 1, 0).sum())
    mean_cls_per_rec = float(n_cls_gene[recovered_mask].mean()) if recovered > 0 else 0.0

    metrics = {
        "N_genes": n_genes,
        "Recovered_genes": recovered,
        "Recovery_pct": round(rec_rate, 2),
        "Pearson_r": round(r_p, 4),
        "Spearman_rho": round(r_s, 4),
        "MARD_pct": round(mard, 2),
        "MeanARD_pct": round(mean_ard, 2),
        "MeanLog2Err": round(mean_lfe, 4),
        "Within20_pct": round(within20, 2),
        "N_pred_clusters": n_pred_clusters_total,
        "Redundant_clusters_total": redundant_total,
        "Redundant_clusters_target": redundant_target,
        "Clusters_per_rec_gene": round(mean_cls_per_rec, 3),
        "Sum_Pearson_r": round(r_p_sum, 4),
        "Sum_Spearman_rho": round(r_s_sum, 4),
        "Sum_MeanLog2Err": round(float(np.mean(np.abs(log_e_sum - log_t))), 4),
        "Sum_Within20_pct": round(float((ard_sum <= 0.20).mean()) * 100.0, 2),
    }

    if not return_per_gene:
        return metrics

    per_gene = pd.DataFrame({
        "gene": genes,
        "y_true": y_true,
        "y_est_max": y_est_max,
        "ard": ard,
        "lfe": lfe,
        "n_cls": n_cls_gene,
    }).set_index("gene")
    return metrics, per_gene


def compare_already_recovered(pg_base, pg_ref):
    """Compare quantification error strictly on genes already recovered in the initial baseline."""
    if pg_base is None or pg_ref is None:
        return {}
    already = pg_base.index[pg_base["y_est_max"] > 0]
    newly = pg_base.index[(pg_base["y_est_max"] == 0) & (pg_ref["y_est_max"] > 0)]
    lost = pg_base.index[(pg_base["y_est_max"] > 0) & (pg_ref["y_est_max"] == 0)]

    out = {
        "AlreadyRec_N": int(len(already)),
        "NewlyRescued_N": int(len(newly)),
        "Lost_N": int(len(lost)),
    }
    if len(already) > 0:
        b = pg_base.loc[already]
        r = pg_ref.loc[already]
        out.update({
            "AlreadyRec_Base_MARD_pct": round(float(np.median(b["ard"])) * 100.0, 2),
            "AlreadyRec_Ref_MARD_pct": round(float(np.median(r["ard"])) * 100.0, 2),
            "AlreadyRec_Base_MeanLog2Err": round(float(np.mean(b["lfe"])), 4),
            "AlreadyRec_Ref_MeanLog2Err": round(float(np.mean(r["lfe"])), 4),
            "AlreadyRec_Base_Within20_pct": round(float((b["ard"] <= 0.20).mean()) * 100.0, 2),
            "AlreadyRec_Ref_Within20_pct": round(float((r["ard"] <= 0.20).mean()) * 100.0, 2),
            "AlreadyRec_ExtraClusters": int((r["n_cls"] - b["n_cls"]).clip(lower=0).sum()),
        })
    return out


def main():
    ap = argparse.ArgumentParser(description="Evaluate downstream gene-level expression quantification.")
    ap.add_argument("--real", required=True, help="Ground-truth gene labels (read_id gene_id).")
    ap.add_argument("--baseline", required=True, help="Unrefined initial clustering (read_id cluster_id).")
    ap.add_argument("--refined", required=True, help="RHC-GS refined complete clustering (read_id cluster_id).")
    ap.add_argument("--threshold", type=int, default=5000, help="Large-cluster threshold (default: 5000).")
    ap.add_argument("--min-reads-sub", type=int, default=500, help="Min true reads per gene in Selected >threshold scope.")
    ap.add_argument("--min-reads-all", type=int, default=100, help="Min true reads per gene in Complete scope.")
    ap.add_argument("--out-json", default=None, help="Optional output JSON summary path.")
    args = ap.parse_args()

    gt = pd.read_csv(args.real, sep=r"\s+", header=None, names=["read", "t"])
    pb = pd.read_csv(args.baseline, sep=r"\s+", header=None, names=["read", "p"])
    pr = pd.read_csv(args.refined, sep=r"\s+", header=None, names=["read", "p"])

    c_cnt = pb[pb["p"] != -1]["p"].value_counts()
    big_c = set(c_cnt[c_cnt > args.threshold].index)
    mask_sub = pb["p"].isin(big_c) & (gt["t"] != -1)
    mask_all = gt["t"] != -1

    sb, pgb_sub = quant_eval(gt.loc[mask_sub, "t"].values, pb.loc[mask_sub, "p"].values, min_true_reads=args.min_reads_sub, return_per_gene=True)
    sr, pgr_sub = quant_eval(gt.loc[mask_sub, "t"].values, pr.loc[mask_sub, "p"].values, min_true_reads=args.min_reads_sub, return_per_gene=True)
    cb, pgb_all = quant_eval(gt.loc[mask_all, "t"].values, pb.loc[mask_all, "p"].values, min_true_reads=args.min_reads_all, return_per_gene=True)
    cr, pgr_all = quant_eval(gt.loc[mask_all, "t"].values, pr.loc[mask_all, "p"].values, min_true_reads=args.min_reads_all, return_per_gene=True)

    res = {
        "selected_baseline": sb,
        "selected_refined": sr,
        "selected_already_recovered_decomposition": compare_already_recovered(pgb_sub, pgr_sub),
        "complete_baseline": cb,
        "complete_refined": cr,
        "complete_already_recovered_decomposition": compare_already_recovered(pgb_all, pgr_all),
    }

    print(json.dumps(res, indent=2))
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
