#!/usr/bin/env python3
"""
Filter pairwise read overlaps from kbm2 stdout and write per-cluster overlap edges
(reads.alns) and raw node degrees (degree).

Usage:
  kbm2 -i reads.fasta -d reads.fasta -n 2000 -l 512 -t 16 | \
      python3 filter_alignments.py --out-dir /path/to/cluster_dir --max-overhang 256 --top-k 20
"""

import argparse
import os
import sys


class Alignment:
    __slots__ = (
        "qry_name", "qry_length", "qry_beg", "qry_end",
        "ref_name", "ref_length", "ref_beg", "ref_end", "match_len",
    )

    def __init__(self, line: str):
        data = line.rstrip("\n").split("\t")
        self.qry_name = data[0]
        self.qry_length = int(data[2])
        self.qry_beg = int(data[3])
        self.qry_end = int(data[4])
        self.ref_name = data[5]
        self.ref_length = int(data[7])
        self.ref_beg = int(data[8])
        self.ref_end = int(data[9])
        self.match_len = int(data[10])


def is_valid_overlap(aln: Alignment, max_overhang: int = 256) -> bool:
    """Return True for full containments or valid dovetail end overlaps."""
    qb, qe, ql = aln.qry_beg, aln.qry_end, aln.qry_length
    rb, re_, rl = aln.ref_beg, aln.ref_end, aln.ref_length

    # Full containment
    if qb <= max_overhang and (ql - qe) <= max_overhang:
        return True
    if rb <= max_overhang and (rl - re_) <= max_overhang:
        return True
    # Dovetail end overlaps
    if (ql - qe) <= max_overhang and rb <= max_overhang:
        return True
    if (rl - re_) <= max_overhang and qb <= max_overhang:
        return True
    return False


def process_batch(alignments, fpe, fpd, max_overhang: int, top_k: int) -> None:
    valid = [a for a in alignments if a.qry_name != a.ref_name and is_valid_overlap(a, max_overhang)]
    if not valid:
        return
    valid.sort(key=lambda a: a.match_len, reverse=True)
    degree = len(valid)
    for idx, aln in enumerate(valid):
        if idx < top_k:
            fpe.write(f"{aln.qry_name}\t{aln.ref_name}\n")
    fpd.write(f"{valid[0].qry_name}\t{degree}\n")


def main():
    ap = argparse.ArgumentParser(description="Filter kbm2 overlaps into per-cluster graph edges and degrees.")
    ap.add_argument("--out-dir", required=True, help="Output directory for reads.alns and degree files.")
    ap.add_argument("--prefix", default="", help="Optional output filename prefix.")
    ap.add_argument("--max-overhang", type=int, default=256, help="Maximum unaligned terminal overhang in bp (default: 256).")
    ap.add_argument("--top-k", type=int, default=20, help="Maximum top overlap neighbors retained per read (default: 20).")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    edge_path = os.path.join(args.out_dir, f"{args.prefix}reads.alns")
    deg_path = os.path.join(args.out_dir, f"{args.prefix}degree")

    active_query = None
    buf = []
    with open(edge_path, "w") as fpe, open(deg_path, "w") as fpd:
        for line in sys.stdin:
            if not line.strip() or line.count("\t") < 10:
                continue
            aln = Alignment(line)
            if aln.qry_name != active_query:
                if buf:
                    process_batch(buf, fpe, fpd, args.max_overhang, args.top_k)
                active_query = aln.qry_name
                buf = [aln]
            else:
                buf.append(aln)
        if buf:
            process_batch(buf, fpe, fpd, args.max_overhang, args.top_k)


if __name__ == "__main__":
    main()
