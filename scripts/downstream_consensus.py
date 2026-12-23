#!/usr/bin/env python3
"""
Downstream Validation 2: Reference-Free Transcript Consensus Reconstruction.

For candidate clusters > `--threshold` reads BEFORE vs. AFTER RHC-GS refinement:
  1. Select up to `--max-reads` (default: 40) reads closest to median cluster length.
  2. Reconstruct one reference-free consensus transcript per cluster with `abpoa -m 0 -r 0`.
  3. Align consensus sequences to the reference genome with `minimap2 -ax splice -uf`.
  4. Intersect primary alignments with annotated GTF gene intervals to report
     distinct reconstructed genes, >=90% and >=95% identity genes, and median identity.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import shutil
import subprocess
import time

import numpy as np
import pandas as pd

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def orient_reads_ref_free(chosen, tmp_dir: str, cid: int, minimap2_bin: str):
    """Strictly reference-free strand orientation of unstranded cDNA reads to the median anchor read."""
    if len(chosen) <= 1:
        return chosen
    anc_fa = os.path.join(tmp_dir, f"anc_{cid}.fa")
    qry_fa = os.path.join(tmp_dir, f"qry_{cid}.fa")
    with open(anc_fa, "w") as fa:
        fa.write(f">{chosen[0][0]}\n{chosen[0][1]}\n")
    with open(qry_fa, "w") as fq:
        for rid, seq in chosen[1:]:
            fq.write(f">{rid}\n{seq}\n")
    p = subprocess.run([minimap2_bin, "-x", "map-ont", "-c", "--secondary=no", anc_fa, qry_fa], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    strand_map = {}
    for line in p.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 5 and parts[0] not in strand_map:
            strand_map[parts[0]] = parts[4]
    os.remove(anc_fa)
    os.remove(qry_fa)
    return [chosen[0]] + [(rid, revcomp(seq) if strand_map.get(rid) == "-" else seq) for rid, seq in chosen[1:]]


def load_refseq_genes(gtf_path: str):
    """Build per-chromosome sorted interval list of annotated genes from a GTF file."""
    gene_bounds = {}
    with open(gtf_path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] not in ("exon", "transcript", "gene"):
                continue
            chrom, start, end = parts[0], int(parts[3]), int(parts[4])
            m = re.search(r'gene_id "([^"]+)"', parts[8])
            if not m:
                continue
            gid = m.group(1)
            key = (chrom, gid)
            if key not in gene_bounds:
                gene_bounds[key] = [start, end]
            else:
                if start < gene_bounds[key][0]:
                    gene_bounds[key][0] = start
                if end > gene_bounds[key][1]:
                    gene_bounds[key][1] = end
    by_chr = defaultdict(list)
    for (chrom, gid), (s, e) in gene_bounds.items():
        by_chr[chrom].append((s, e, gid))
    for chrom in by_chr:
        by_chr[chrom].sort()
    return by_chr


def match_gene(by_chr, chrom: str, start: int, end: int, min_overlap: int = 100):
    """Return the annotated gene with the largest genomic overlap against [start, end]."""
    genes = by_chr.get(chrom, [])
    if not genes:
        return None
    best_g, best_ov = None, 0
    for gs, ge, gid in genes:
        if gs > end:
            break
        if ge < start:
            continue
        ov = min(end, ge) - max(start, gs)
        if ov > best_ov:
            best_ov = ov
            best_g = gid
    return best_g if best_ov >= min_overlap else None


def parse_cigar_stats(cigar: str, nm: int):
    """Compute reference span, aligned query length, and edit-distance identity from CIGAR + NM."""
    ref_span = 0
    aln_len = 0
    qry_aln = 0
    for n_str, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar):
        n = int(n_str)
        if op in ("M", "=", "X"):
            ref_span += n
            aln_len += n
            qry_aln += n
        elif op == "D":
            ref_span += n
            aln_len += n
        elif op == "N":
            ref_span += n
        elif op == "I":
            aln_len += n
            qry_aln += n
    identity = max(0.0, 1.0 - nm / aln_len) * 100.0 if aln_len > 0 else 0.0
    return ref_span, qry_aln, identity


def build_consensus_for_clusters(fasta_path: str, cluster_to_rids: dict, out_fa: str, tmp_dir: str, abpoa_bin: str, max_reads: int = 40, workers: int = 12, unstranded: bool = False, minimap2_bin: str = "minimap2"):
    """Stream reads once, sample up to max_reads closest to median length per cluster, and run abPOA."""
    wanted = {r: cid for cid, rlist in cluster_to_rids.items() for r in rlist}
    seqs_by_cid = defaultdict(list)
    cur_cid = None
    cur_rid = None
    buf = []

    with open(fasta_path) as fin:
        for line in fin:
            if line.startswith(">"):
                if cur_cid is not None:
                    seqs_by_cid[cur_cid].append((cur_rid, "".join(buf)))
                rid = line[1:].strip().split()[0]
                cur_cid = wanted.get(rid, None)
                cur_rid = rid
                buf = []
            elif cur_cid is not None:
                buf.append(line.strip())
        if cur_cid is not None:
            seqs_by_cid[cur_cid].append((cur_rid, "".join(buf)))

    os.makedirs(tmp_dir, exist_ok=True)

    def _run_one(item):
        cid, s_list = item
        if len(s_list) == 0:
            return None
        lens = np.array([len(s) for _, s in s_list])
        med = float(np.median(lens))
        order = np.argsort(np.abs(lens - med))[:max_reads]
        chosen = [s_list[i] for i in order]
        if len(chosen) == 1:
            return f">cluster_{cid}_n{len(s_list)}\n{chosen[0][1]}\n"
        if unstranded:
            chosen = orient_reads_ref_free(chosen, tmp_dir, cid, minimap2_bin)
        chosen = sorted(chosen, key=lambda x: -len(x[1]))
        in_tmp = os.path.join(tmp_dir, f"c_{cid}.fa")
        with open(in_tmp, "w") as ft:
            for rid, seq in chosen:
                ft.write(f">{rid}\n{seq}\n")
        p = subprocess.run([abpoa_bin, "-m", "0", "-r", "0", in_tmp], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        os.remove(in_tmp)
        cns_lines = [line.strip() for line in p.stdout.splitlines() if line.strip() and not line.startswith(">")]
        cns_seq = "".join(cns_lines)
        if len(cns_seq) >= 100:
            return f">cluster_{cid}_n{len(s_list)}\n{cns_seq}\n"
        return None

    n_cns = 0
    with ThreadPoolExecutor(max_workers=workers) as ex, open(out_fa, "w") as fout:
        for res in ex.map(_run_one, sorted(seqs_by_cid.items())):
            if res:
                fout.write(res)
                n_cns += 1
    return n_cns


def align_and_score(cns_fa: str, sam_out: str, ref_genes: dict, minimap2_bin: str, ref_genome: str, ref_bed: str = None, threads: int = 16, stranded: bool = True):
    cmd = [minimap2_bin, "-ax", "splice"]
    if stranded:
        cmd.append("-uf")
    cmd.extend(["--secondary=no", "-t", str(threads)])
    if ref_bed:
        cmd.extend(["--junc-bed", ref_bed])
    cmd.extend([ref_genome, cns_fa])
    with open(sam_out, "w") as fout:
        subprocess.run(cmd, stdout=fout, stderr=subprocess.DEVNULL, check=True)

    with open(cns_fa) as f:
        total_cns = sum(1 for line in f if line.startswith(">"))

    mapped = 0
    matched_to_gene = 0
    identities = []
    genes_all, genes_hi90, genes_hi95 = set(), set(), set()

    with open(sam_out) as f:
        for line in f:
            if line.startswith("@"):
                continue
            parts = line.rstrip("\n").split("\t")
            flag = int(parts[1])
            if (flag & 4) or (flag & 256) or (flag & 2048):
                continue
            mapped += 1
            chrom = parts[2]
            pos = int(parts[3])
            cigar = parts[5]
            nm = 0
            for tag in parts[11:]:
                if tag.startswith("NM:i:"):
                    nm = int(tag[5:])
                    break
            ref_span, _, ident = parse_cigar_stats(cigar, nm)
            identities.append(ident)
            g = match_gene(ref_genes, chrom, pos, pos + ref_span)
            if g is not None:
                matched_to_gene += 1
                genes_all.add(g)
                if ident >= 90.0:
                    genes_hi90.add(g)
                if ident >= 95.0:
                    genes_hi95.add(g)

    return {
        "N_consensus": total_cns,
        "N_mapped": mapped,
        "N_unmapped": total_cns - mapped,
        "Mapped_pct": round(mapped / total_cns * 100.0, 2) if total_cns else 0.0,
        "Median_Identity_pct": round(float(np.median(identities)), 2) if identities else 0.0,
        "Mean_Identity_pct": round(float(np.mean(identities)), 2) if identities else 0.0,
        "Reconstructed_RefSeq_Genes": len(genes_all),
        "Redundant_gene_consensuses": matched_to_gene - len(genes_all),
        "Genes_ID90": len(genes_hi90),
        "Genes_ID95": len(genes_hi95),
    }


def main():
    ap = argparse.ArgumentParser(description="Downstream reference-free abPOA transcript consensus validation.")
    ap.add_argument("--fasta", required=True, help="Input long-read RNA FASTA file.")
    ap.add_argument("--baseline", required=True, help="Unrefined initial clustering (read_id cluster_id).")
    ap.add_argument("--refined", required=True, help="RHC-GS refined complete clustering (read_id cluster_id).")
    ap.add_argument("--ref-genome", required=True, help="Reference genome FASTA for minimap2 spliced alignment.")
    ap.add_argument("--ref-gtf", required=True, help="Reference gene annotation GTF file.")
    ap.add_argument("--ref-bed", default=None, help="Optional splice-junction BED file for minimap2 --junc-bed.")
    ap.add_argument("--out-dir", required=True, help="Output directory for consensus FASTAs, SAMs, and summary JSON.")
    ap.add_argument("--abpoa", default="abpoa", help="Path to abpoa binary (default: abpoa in PATH).")
    ap.add_argument("--minimap2", default="minimap2", help="Path to minimap2 binary (default: minimap2 in PATH).")
    ap.add_argument("--threshold", type=int, default=5000, help="Large-cluster threshold (default: 5000).")
    ap.add_argument("--max-reads", type=int, default=40, help="Max median-length reads per cluster for abPOA (default: 40).")
    ap.add_argument("--threads", type=int, default=16, help="CPU threads for minimap2 and parallel abPOA.")
    ap.add_argument("--unstranded", action="store_true", help="Enable reference-free anchor-read strand orientation before abPOA and strand-agnostic minimap2 spliced alignment (recommended for unstranded ONT cDNA).")
    args = ap.parse_args()

    abpoa_bin = args.abpoa if os.path.isabs(args.abpoa) else (shutil.which(args.abpoa) or args.abpoa)
    mm2_bin = args.minimap2 if os.path.isabs(args.minimap2) else (shutil.which(args.minimap2) or args.minimap2)
    os.makedirs(args.out_dir, exist_ok=True)

    ref_genes = load_refseq_genes(args.ref_gtf)
    pb = pd.read_csv(args.baseline, sep=r"\s+", header=None, names=["read", "p"])
    pr = pd.read_csv(args.refined, sep=r"\s+", header=None, names=["read", "p"])

    c_cnt = pb[pb["p"] != -1]["p"].value_counts()
    big_c = set(c_cnt[c_cnt > args.threshold].index)
    mask_big = pb["p"].isin(big_c)

    results = {}
    for method_name, df_use in [("Unrefined", pb[mask_big]), ("RHC-GS", pr[mask_big])]:
        c2r = defaultdict(list)
        for r, c in zip(df_use["read"].values, df_use["p"].values):
            if c != -1:
                c2r[int(c)].append(r)
        fa_out = os.path.join(args.out_dir, f"{method_name}_consensus.fa")
        sam_out = os.path.join(args.out_dir, f"{method_name}_consensus.sam")
        t0 = time.time()
        build_consensus_for_clusters(
            args.fasta, c2r, fa_out, os.path.join(args.out_dir, f"tmp_{method_name}"),
            abpoa_bin=abpoa_bin, max_reads=args.max_reads, workers=min(12, args.threads),
            unstranded=args.unstranded, minimap2_bin=mm2_bin,
        )
        res = align_and_score(
            fa_out, sam_out, ref_genes,
            minimap2_bin=mm2_bin, ref_genome=args.ref_genome, ref_bed=args.ref_bed,
            threads=args.threads, stranded=(not args.unstranded),
        )
        res["elapsed_s"] = round(time.time() - t0, 2)
        results[method_name] = res
        print(
            f"{method_name:10s}: #Cns={res['N_consensus']:3d} | Mapped={res['Mapped_pct']:5.1f}% | "
            f"MedID={res['Median_Identity_pct']:5.2f}% | Genes={res['Reconstructed_RefSeq_Genes']:3d} "
            f"(>=90%ID: {res['Genes_ID90']:3d}, >=95%ID: {res['Genes_ID95']:3d})"
        )

    out_json = os.path.join(args.out_dir, "downstream_consensus_summary.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved consensus validation summary to {out_json}")


if __name__ == "__main__":
    main()
