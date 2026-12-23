#!/usr/bin/env python3
"""
RHC-GS: End-to-End Per-Cluster Reference-Free Post-Hoc Cluster Refiner.

Refines initial long-read RNA clustering outputs (GeLuster, RATTLE, isONclust3,
or any two-column `read_id cluster_id` file) strictly on candidate clusters
exceeding `--threshold` reads (default: 5,000), leaving all clusters <= threshold
untouched.

Stages:
  Stage 0: Extract candidate clusters > threshold into per-cluster FASTA files.
  Stage 1: Per-cluster overlap graph (kbm2 + filter_alignments.py) & 4-mer vectors (seq2vec).
  Stage 2: Per-cluster degree-aware sampling + UMAP/HDBSCAN + Gate 1 (RAPIDS cuML).
  Stage 3: Per-cluster 2-layer GraphSAGE + Gate 2 (intra-edge >= 0.90, Q >= 0.30) (PyG).
  Stage 4: Optional unified evaluation (when --real-all is provided).
"""

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter

import pandas as pd

PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_bin(cli_val: str, env_key: str, default_name: str) -> str:
    cand = cli_val or os.environ.get(env_key) or default_name
    found = shutil.which(cand) if not os.path.isabs(cand) else (cand if os.path.exists(cand) else None)
    if not found:
        raise FileNotFoundError(
            f"Could not locate executable '{cand}'. Pass the CLI flag or set {env_key} / add it to PATH."
        )
    return found


def parse_rss_mb(stderr_text: str) -> float:
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr_text)
    return int(m.group(1)) / 1024.0 if m else 0.0


def build_per_cluster_inputs(
    fasta_path: str,
    pred_file: str,
    work_dir: str,
    kbm2_bin: str,
    seq2vec_bin: str,
    threshold: int = 5000,
    threads: int = 16,
    min_overlap: int = 512,
    max_overhang: int = 256,
    top_k: int = 20,
    keep_fastas: bool = False,
):
    """Extract >threshold clusters and construct per-cluster overlap graphs and 4-mer vectors."""
    t0 = time.time()
    pr = pd.read_csv(pred_file, sep=r"\s+", header=None, names=["read", "p"])
    c_cnt = pr[pr["p"] != -1]["p"].value_counts()
    big_cids = sorted(c_cnt[c_cnt > threshold].index.tolist(), key=lambda c: -int(c_cnt[c]))
    big_set = set(big_cids)

    rid_to_cid = dict(zip(pr.loc[pr["p"].isin(big_set), "read"], pr.loc[pr["p"].isin(big_set), "p"]))
    print(f"[Stage 0] Found {len(big_cids)} candidate clusters > {threshold} ({len(rid_to_cid)} reads total)", flush=True)

    if len(big_cids) == 0:
        return [], {
            "stage0_extract_s": round(time.time() - t0, 2),
            "stage1_kbm2_s": 0.0,
            "stage1_seq2vec_s": 0.0,
            "peak_kbm2_mb": 0.0,
            "peak_seq2vec_mb": 0.0,
        }

    c_dir = os.path.join(work_dir, "clusters")
    os.makedirs(c_dir, exist_ok=True)

    fa_handles, id_handles = {}, {}
    counts = Counter()
    for cid in big_cids:
        cd = os.path.join(c_dir, f"c_{cid}")
        os.makedirs(cd, exist_ok=True)
        fa_handles[cid] = open(os.path.join(cd, "reads.fasta"), "w")
        id_handles[cid] = open(os.path.join(cd, "read_ids"), "w")

    cur_cid = None
    opener = gzip.open if fasta_path.endswith(".gz") else open
    with opener(fasta_path, "rt") as fin:
        for line in fin:
            if line.startswith(">"):
                rid = line[1:].strip().split()[0]
                cur_cid = rid_to_cid.get(rid, None)
                if cur_cid is not None:
                    fa_handles[cur_cid].write(f">{rid}\n")
                    id_handles[cur_cid].write(f"{rid}\n")
                    counts[cur_cid] += 1
            elif cur_cid is not None:
                fa_handles[cur_cid].write(line)

    for h in fa_handles.values():
        h.close()
    for h in id_handles.values():
        h.close()

    t_ext = time.time() - t0
    print(f"[Stage 0] Demultiplexed {sum(counts.values())} reads in {t_ext:.1f}s", flush=True)

    filter_script = os.path.join(PKG_DIR, "filter_alignments.py")
    has_gnu_time = os.path.exists("/usr/bin/time")
    t_kbm2 = t_s2v = peak_kbm2 = peak_s2v = 0.0

    for idx_c, cid in enumerate(big_cids):
        cd = os.path.join(c_dir, f"c_{cid}")
        fa_p = os.path.join(cd, "reads.fasta")
        alns_p = os.path.join(cd, "reads.alns")
        deg_p = os.path.join(cd, "degree")
        mer_p = os.path.join(cd, "4mers")

        if not (os.path.exists(alns_p) and os.path.exists(deg_p)):
            tk0 = time.time()
            kbm_prefix = "/usr/bin/time -v " if has_gnu_time else ""
            cmd_kbm = (
                f"{kbm_prefix}\"{kbm2_bin}\" -i \"{fa_p}\" -d \"{fa_p}\" -n 2000 -l {min_overlap} -t {threads} "
                f"2> \"{cd}/kbm2.time.log\" | \"{sys.executable}\" \"{filter_script}\" "
                f"--out-dir \"{cd}\" --max-overhang {max_overhang} --top-k {top_k}"
            )
            subprocess.run(cmd_kbm, shell=True, check=True)
            t_kbm2 += time.time() - tk0
            if os.path.exists(f"{cd}/kbm2.time.log"):
                with open(f"{cd}/kbm2.time.log") as lf:
                    peak_kbm2 = max(peak_kbm2, parse_rss_mb(lf.read()))

        if not os.path.exists(mer_p):
            ts0 = time.time()
            cmd_s2v = (["/usr/bin/time", "-v"] if has_gnu_time else []) + [
                seq2vec_bin, "-f", fa_p, "-o", mer_p, "-k", "4", "-t", str(threads)
            ]
            p_s2v = subprocess.run(cmd_s2v, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
            t_s2v += time.time() - ts0
            peak_s2v = max(peak_s2v, parse_rss_mb(p_s2v.stderr))

        if not keep_fastas and os.path.exists(fa_p):
            os.remove(fa_p)

        if (idx_c + 1) % 10 == 0 or (idx_c + 1) == len(big_cids):
            print(f"  [Stage 1] Built graph+4mers for {idx_c+1}/{len(big_cids)} clusters (kbm2={t_kbm2:.1f}s, seq2vec={t_s2v:.1f}s)", flush=True)

    timing = {
        "stage0_extract_s": round(t_ext, 2),
        "stage1_kbm2_s": round(t_kbm2, 2),
        "stage1_seq2vec_s": round(t_s2v, 2),
        "peak_kbm2_mb": round(peak_kbm2, 2),
        "peak_seq2vec_mb": round(peak_s2v, 2),
    }
    return big_cids, timing


def main():
    ap = argparse.ArgumentParser(description="RHC-GS: Per-cluster gated refinement of long-read RNA clusters.")
    ap.add_argument("--fasta", required=True, help="Input long-read RNA FASTA file.")
    ap.add_argument("--pred-all", required=True, help="Initial clustering file (two columns: read_id cluster_id).")
    ap.add_argument("--work-dir", required=True, help="Output directory for refined clusters and logs.")
    ap.add_argument("--real-all", default=None, help="Optional ground-truth gene labels for post-hoc evaluation.")
    ap.add_argument("--tag", default="RHC-GS", help="Run label for logging.")
    ap.add_argument("--threshold", type=int, default=5000, help="Refine only clusters > threshold reads (default: 5000).")
    ap.add_argument("--threads", type=int, default=16, help="CPU threads for kbm2 and seq2vec (default: 16).")
    ap.add_argument("--min-overlap", type=int, default=512, help="Minimum overlap length L_overlap in bp (default: 512).")
    ap.add_argument("--max-overhang", type=int, default=256, help="Maximum terminal overhang L_overhang in bp (default: 256).")
    ap.add_argument("--top-k", type=int, default=20, help="Top overlap edges retained per read (default: 20).")
    ap.add_argument("--min-non-iso", type=int, default=500, help="Minimum non-isolated reads/edges in Gate 1 (default: 500).")
    ap.add_argument("--epochs", type=int, default=15, help="GraphSAGE training epochs (default: 15).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    ap.add_argument("--sil-thresh", type=float, default=0.45, help="Gate 1 silhouette cutoff (default: 0.45).")
    ap.add_argument("--intra-thresh", type=float, default=0.90, help="Gate 2 intra-cluster edge fraction cutoff (default: 0.90).")
    ap.add_argument("--mod-thresh", type=float, default=0.30, help="Gate 2 Newman-Girvan modularity cutoff (default: 0.30).")
    ap.add_argument("--min-conn-frac", type=float, default=0.0, help="Optional Gate 2 minimum connected-node fraction (default: 0.0).")
    ap.add_argument("--classifier", choices=["graphsage", "mlp"], default="graphsage", help="Step 4 inductive classifier: graphsage (default) or mlp (fast option for noisy ONT).")
    ap.add_argument("--kbm2", default=None, help="Path to kbm2 binary (or set RHC_GS_KBM2 / PATH).")
    ap.add_argument("--seq2vec", default=None, help="Path to seq2vec binary (or set RHC_GS_SEQ2VEC / PATH).")
    ap.add_argument("--rapids-python", default=None, help="Python executable with RAPIDS cuML (or set RHC_GS_RAPIDS_PYTHON).")
    ap.add_argument("--torch-python", default=None, help="Python executable with PyTorch+PyG (or set RHC_GS_TORCH_PYTHON).")
    ap.add_argument("--keep-fastas", action="store_true", help="Retain intermediate per-cluster FASTA files.")
    args = ap.parse_args()

    kbm2_bin = resolve_bin(args.kbm2, "RHC_GS_KBM2", "kbm2")
    seq2vec_bin = resolve_bin(args.seq2vec, "RHC_GS_SEQ2VEC", "seq2vec")
    py_rapids = resolve_bin(args.rapids_python, "RHC_GS_RAPIDS_PYTHON", sys.executable)
    py_torch = resolve_bin(args.torch_python, "RHC_GS_TORCH_PYTHON", sys.executable)

    os.makedirs(args.work_dir, exist_ok=True)
    t_total0 = time.time()
    big_cids, timing = build_per_cluster_inputs(
        args.fasta, args.pred_all, args.work_dir,
        kbm2_bin=kbm2_bin, seq2vec_bin=seq2vec_bin,
        threshold=args.threshold, threads=args.threads,
        min_overlap=args.min_overlap, max_overhang=args.max_overhang,
        top_k=args.top_k, keep_fastas=args.keep_fastas,
    )

    if len(big_cids) == 0:
        out_clusters = os.path.join(args.work_dir, "refined_complete_clusters.txt")
        shutil.copyfile(args.pred_all, out_clusters)
        print(f"[{args.tag}] No clusters > {args.threshold}; copied initial clustering unchanged to {out_clusters}.", flush=True)
        return

    has_gnu_time = os.path.exists("/usr/bin/time")
    time_prefix = ["/usr/bin/time", "-v"] if has_gnu_time else []

    # Stage 2: Gate 1 (RAPIDS cuML)
    t2 = time.time()
    cmd2 = time_prefix + [
        py_rapids, os.path.join(PKG_DIR, "step14_gate1.py"),
        "--clusters-dir", os.path.join(args.work_dir, "clusters"),
        "--out-dir", args.work_dir,
        "--sil-thresh", str(args.sil_thresh),
        "--min-non-iso", str(args.min_non_iso),
        "--seed", str(args.seed),
    ]
    p2 = subprocess.run(cmd2, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    timing["stage2_umap_hdbscan_s"] = round(time.time() - t2, 2)
    timing["peak_rapids_mb"] = round(parse_rss_mb(p2.stderr), 2)
    with open(os.path.join(args.work_dir, "step14.log"), "w") as lf:
        lf.write(p2.stdout + "\n---STDERR---\n" + p2.stderr)
    if p2.returncode != 0:
        raise RuntimeError(f"Stage 2 (Gate 1) failed for {args.tag}:\n{p2.stderr[-1500:]}")

    # Stage 3: GraphSAGE + Gate 2 (PyTorch Geometric)
    t3 = time.time()
    cmd3 = time_prefix + [
        py_torch, os.path.join(PKG_DIR, "step5_graphsage_gate2.py"),
        "--work-dir", args.work_dir,
        "--pred-all", args.pred_all,
        "--threshold", str(args.threshold),
        "--epochs", str(args.epochs),
        "--intra-thresh", str(args.intra_thresh),
        "--mod-thresh", str(args.mod_thresh),
        "--min-conn-frac", str(args.min_conn_frac),
        "--classifier", args.classifier,
        "--seed", str(args.seed),
    ]
    if args.real_all:
        cmd3.extend(["--real-all", args.real_all])
    p3 = subprocess.run(cmd3, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    timing["stage3_graphsage_s"] = round(time.time() - t3, 2)
    timing["peak_pytorch_mb"] = round(parse_rss_mb(p3.stderr), 2)
    timing["total_s"] = round(time.time() - t_total0, 2)
    with open(os.path.join(args.work_dir, "step5.log"), "w") as lf:
        lf.write(p3.stdout + "\n---STDERR---\n" + p3.stderr)
    if p3.returncode != 0:
        raise RuntimeError(f"Stage 3 (GraphSAGE/Gate 2) failed for {args.tag}:\n{p3.stderr[-1500:]}")

    sum_path = os.path.join(args.work_dir, "gated_summary.json")
    with open(sum_path) as sf:
        s = json.load(sf)
    s["timing"] = timing
    with open(sum_path, "w") as sf:
        json.dump(s, sf, indent=2)
    print(f"[{args.tag}] COMPLETE in {timing['total_s']}s | splits={s['accepted_splits']}/{s['total_large_clusters']} | output={os.path.join(args.work_dir, 'refined_complete_clusters.txt')}", flush=True)


if __name__ == "__main__":
    main()
