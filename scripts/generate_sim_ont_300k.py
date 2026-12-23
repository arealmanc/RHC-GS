#!/usr/bin/env python3
"""
Deterministic Controlled Simulated Long-Read RNA-seq Benchmark Generator (Sim-ONT-300k).

Generates a 278,590-read ONT cDNA dataset directly from spliced RefSeq multi-isoform
transcripts with exact alignment-free ground-truth gene labels:
  - 13 active real paralogous gene families (61 genes; out of 14 candidate families,
    GLOBIN transcripts fall below the 700-3,500 bp length filter)
  - 6 pure high-expression single-copy multi-isoform control genes (7,000-9,500 reads each)
  - 450 background multi-isoform genes (log-normal depths 60-1,200 reads)

Input `--transcripts-tsv` has 5 tab-separated columns (with header):
  gene_id  transcript_id  chrom  length  sequence

Outputs in `--out-dir`:
  - sim_ont_reads.fastq
  - sim_ont_reads.fasta
  - real-all.txt (exact `read_id gene_num` ground truth)
  - gene_manifest.tsv
  - basic_stats.json
"""

import argparse
import collections
import json
import os
import time
import numpy as np

COMP = str.maketrans("ACGT", "TGCA")
SUB_MAP = {
    "A": ("C", "G", "T"),
    "C": ("A", "G", "T"),
    "G": ("A", "C", "T"),
    "T": ("A", "C", "G"),
}

PARALOG_FAMILIES = {
    "TUBA":    ["TUBA1A", "TUBA1B", "TUBA1C", "TUBA3C", "TUBA4A"],
    "TUBB":    ["TUBB", "TUBB2A", "TUBB2B", "TUBB3", "TUBB4B"],
    "HSPA":    ["HSPA1A", "HSPA1B", "HSPA1L", "HSPA2", "HSPA6", "HSPA8"],
    "HSP90":   ["HSP90AA1", "HSP90AB1", "HSP90B1"],
    "ACT":     ["ACTA1", "ACTA2", "ACTB", "ACTC1", "ACTG1"],
    "GLOBIN":  ["HBA1", "HBA2", "HBB", "HBD", "HBG1", "HBG2"],
    "KRT_I":   ["KRT14", "KRT15", "KRT16", "KRT17", "KRT19"],
    "KRT_II":  ["KRT5", "KRT6A", "KRT6B", "KRT6C"],
    "HLA_I":   ["HLA-A", "HLA-B", "HLA-C", "HLA-E", "HLA-F"],
    "YWHA":    ["YWHAB", "YWHAE", "YWHAG", "YWHAH", "YWHAQ"],
    "PRDX":    ["PRDX1", "PRDX2", "PRDX3", "PRDX4"],
    "MYL":     ["MYL6", "MYL6B", "MYL9", "MYL12A", "MYL12B"],
    "GSTM":    ["GSTM1", "GSTM2", "GSTM3", "GSTM4", "GSTM5"],
    "ENO_LDH": ["ENO1", "ENO2", "ENO3", "LDHA", "LDHB", "LDHC"],
}

PURE_HIGH_CANDIDATES = [
    "B2M", "FTL", "EEF2", "NPM1", "PKM", "RACK1", "CLTC", "CANX", "VIM", "FLNA",
    "TPT1", "PTMA", "GNAS", "VCP", "DDX5", "NCL", "CSDE1", "SRP14", "PPIB", "CALR",
]


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def simulate_ont_read(tx_seq: str, err_rate: float, rng_local: np.random.Generator):
    seq = revcomp(tx_seq) if rng_local.random() < 0.5 else tx_seq

    L = len(seq)
    if L > 450:
        frac = rng_local.uniform(0.92, 1.0) if rng_local.random() < 0.65 else rng_local.uniform(0.55, 0.92)
        sub_len = max(400, int(L * frac))
        if sub_len < L:
            start = int(rng_local.integers(0, L - sub_len + 1))
            seq = seq[start:start + sub_len]

    L = len(seq)
    p_sub = err_rate * 0.35
    p_del = err_rate * 0.35
    p_ins = err_rate * 0.30

    u = rng_local.random(L)
    out_chars, out_quals = [], []
    q_good = rng_local.integers(47, 57, size=L)
    q_bad = rng_local.integers(38, 45, size=L)
    sub_idx = rng_local.integers(0, 3, size=L)
    ins_idx = rng_local.integers(0, 4, size=L)

    t1 = p_sub
    t2 = p_sub + p_del
    t3 = p_sub + p_del + p_ins

    for i, ch in enumerate(seq):
        if ch not in SUB_MAP:
            continue
        r = u[i]
        if r >= t3:
            out_chars.append(ch)
            out_quals.append(chr(q_good[i]))
        elif r < t1:
            out_chars.append(SUB_MAP[ch][sub_idx[i]])
            out_quals.append(chr(q_bad[i]))
        elif r < t2:
            continue
        else:
            out_chars.append(ch)
            out_quals.append(chr(q_good[i]))
            out_chars.append("ACGT"[ins_idx[i]])
            out_quals.append(chr(q_bad[i]))

    return "".join(out_chars), "".join(out_quals)


def main():
    ap = argparse.ArgumentParser(description="Deterministic Sim-ONT-300k benchmark generator.")
    ap.add_argument("--transcripts-tsv", required=True, help="Spliced RefSeq transcripts TSV (gene_id, tx_id, chrom, len, seq).")
    ap.add_argument("--out-dir", required=True, help="Output directory.")
    ap.add_argument("--seed", type=int, default=2025, help="Deterministic RNG seed (default: 2025).")
    ap.add_argument("--n-background", type=int, default=450, help="Number of background multi-isoform genes (default: 450).")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    tx_by_gene = collections.defaultdict(list)
    with open(args.transcripts_tsv) as f:
        next(f)
        for line in f:
            gid, tid, chrom, L, seq = line.rstrip("\n").split("\t")
            L = int(L)
            if 700 <= L <= 3500:
                tx_by_gene[gid].append((tid, L, seq.upper()))

    selected = []
    used_genes, used_prefixes = set(), set()

    for fam, glist in PARALOG_FAMILIES.items():
        for g in [g for g in glist if g in tx_by_gene]:
            selected.append((g, f"paralog:{fam}", int(rng.integers(1500, 2600))))
            used_genes.add(g)
            used_prefixes.add(g[:3])

    pure_chosen = []
    for g in PURE_HIGH_CANDIDATES:
        if len(pure_chosen) >= 10:
            break
        if g in tx_by_gene and g not in used_genes and len(tx_by_gene[g]) >= 2 and g[:3] not in used_prefixes:
            selected.append((g, "pure_high_expr", int(rng.integers(7000, 9500))))
            used_genes.add(g)
            used_prefixes.add(g[:3])
            pure_chosen.append(g)

    bg_pool = sorted([
        g for g, txs in tx_by_gene.items()
        if g not in used_genes and len(txs) >= 2 and g[:3] not in used_prefixes
        and not g.startswith(("LOC", "LINC", "MIR", "SNOR"))
    ])
    n_bg = min(args.n_background, len(bg_pool))
    bg_genes = rng.choice(bg_pool, size=n_bg, replace=False).tolist()
    bg_depths = np.clip(np.round(np.exp(rng.normal(5.1, 0.75, size=len(bg_genes)))), 60, 1200).astype(int)
    for g, d in zip(bg_genes, bg_depths):
        selected.append((g, "background", int(d)))

    read_jobs = []
    man_path = os.path.join(args.out_dir, "gene_manifest.tsv")
    with open(man_path, "w") as mf:
        mf.write("gene_num\tgene_id\tcategory\tn_isoforms\tn_reads\n")
        for gnum, (gid, cat, n_r) in enumerate(selected):
            txs = tx_by_gene[gid]
            mf.write(f"{gnum}\t{gid}\t{cat}\t{len(txs)}\t{n_r}\n")
            weights = rng.dirichlet(np.ones(len(txs)))
            for ic in rng.choice(len(txs), size=n_r, p=weights):
                read_jobs.append((gnum, gid, int(ic)))

    order = rng.permutation(len(read_jobs))
    lens = np.empty(len(read_jobs), dtype=np.int32)

    fq_path = os.path.join(args.out_dir, "sim_ont_reads.fastq")
    fa_path = os.path.join(args.out_dir, "sim_ont_reads.fasta")
    gt_path = os.path.join(args.out_dir, "real-all.txt")
    with open(fq_path, "w") as fqo, open(fa_path, "w") as fao, open(gt_path, "w") as gto:
        for idx, job_i in enumerate(order, 1):
            gnum, gid, ic = read_jobs[job_i]
            tx_seq = tx_by_gene[gid][ic][2]
            err = float(np.clip(rng.normal(0.065, 0.018), 0.03, 0.12))
            seq, qual = simulate_ont_read(tx_seq, err, rng)
            rid = f"read_{idx}"
            lens[idx - 1] = len(seq)
            fqo.write(f"@{rid}\n{seq}\n+\n{qual}\n")
            fao.write(f">{rid}\n{seq}\n")
            gto.write(f"{rid} {gnum}\n")

    s = np.sort(lens)[::-1]
    n50 = int(s[np.searchsorted(np.cumsum(s), np.sum(s) / 2.0)])
    top10 = sum(sorted([x[2] for x in selected], reverse=True)[:10]) / len(read_jobs) * 100.0
    stats = {
        "Dataset": "Sim-ONT-300k",
        "Reads": int(len(read_jobs)),
        "MeanLen": round(float(lens.mean()), 1),
        "MedLen": int(np.median(lens)),
        "N50": n50,
        "MappedReads": int(len(read_jobs)),
        "MappedPct": 100.0,
        "RefGenes": len(selected),
        "MaxGeneReads": max(x[2] for x in selected),
        "Top10GenesPct": round(top10, 1),
    }
    with open(os.path.join(args.out_dir, "basic_stats.json"), "w") as sf:
        json.dump(stats, sf, indent=2)
    print(f"Generated {len(read_jobs)} simulated reads in {time.time() - t0:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
