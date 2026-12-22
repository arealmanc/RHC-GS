#!/usr/bin/env bash
# ==============================================================================
# Exact reproducible commands for upstream long-read RNA clustering baselines,
# reference-based ground-truth locus construction, and five-seed RHC-GS runs.
#
# Tested software versions / commits (see configs/tool_versions_and_commands.md):
#   - GeLuster:   commit 91ccb44
#   - RATTLE:     commit a892888
#   - isONclust3: v0.3.0
#   - CARNAC-LR:  commit f33cc34 (failed to generate clusters on all 6 datasets)
#   - minimap2:   v2.26-r1175
#   - kbm2:       v2.5 (wtdbg2)
#   - seq2vec:    commit 18b2556
#   - abPOA:      v1.5.7
# ==============================================================================
set -euo pipefail

usage() {
  cat <<EOF
Usage:
  bash scripts/run_baselines.sh --reads-fastq reads.fastq --reads-fasta reads.fasta \\
      --mode {pacbio|cdna|drna} --out-dir ./benchmark_out [--threads 16] \\
      [--ref-genome ref.fa --ref-bed ref.bed]
EOF
  exit 1
}

READS_FQ=""
READS_FA=""
MODE="cdna"
OUT_DIR=""
THREADS=16
REF_FA=""
REF_BED=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --reads-fastq) READS_FQ="$2"; shift 2 ;;
    --reads-fasta) READS_FA="$2"; shift 2 ;;
    --mode)        MODE="$2"; shift 2 ;;
    --out-dir)     OUT_DIR="$2"; shift 2 ;;
    --threads)     THREADS="$2"; shift 2 ;;
    --ref-genome)  REF_FA="$2"; shift 2 ;;
    --ref-bed)     REF_BED="$2"; shift 2 ;;
    *) usage ;;
  esac
done

[[ -z "${READS_FQ}" || -z "${READS_FA}" || -z "${OUT_DIR}" ]] && usage
mkdir -p "${OUT_DIR}"

case "${MODE}" in
  pacbio) GEL_MODE="PacBio"; ISO_MODE="pacbio" ;;
  cdna)   GEL_MODE="cDNA";   ISO_MODE="ont"    ;;
  drna)   GEL_MODE="dRNA";   ISO_MODE="ont"    ;;
  *) echo "Unknown mode: ${MODE}"; exit 1 ;;
esac

echo "[1/4] Running GeLuster (mode=${GEL_MODE})..."
mkdir -p "${OUT_DIR}/geluster"
GeLuster -r "${READS_FA}" -f fa -s "${GEL_MODE}" -t "${THREADS}" -o "${OUT_DIR}/geluster"

echo "[2/4] Running RATTLE..."
mkdir -p "${OUT_DIR}/rattle"
rattle cluster -i "${READS_FQ}" -t "${THREADS}" -o "${OUT_DIR}/rattle"
rattle cluster_summary -i "${READS_FQ}" -c "${OUT_DIR}/rattle/clusters.out" > "${OUT_DIR}/rattle/cluster_summary.tsv"

echo "[3/4] Running isONclust3 v0.3.0 (mode=${ISO_MODE})..."
mkdir -p "${OUT_DIR}/isonclust3_nomerge"
isONclust3 --fastq "${READS_FQ}" --mode "${ISO_MODE}" --outfolder "${OUT_DIR}/isonclust3_nomerge"

if [[ "${ISO_MODE}" == "pacbio" ]]; then
  mkdir -p "${OUT_DIR}/isonclust3_postcluster"
  isONclust3 --fastq "${READS_FQ}" --mode "${ISO_MODE}" --post-cluster --outfolder "${OUT_DIR}/isonclust3_postcluster"
fi

if [[ -n "${REF_FA}" && -n "${REF_BED}" ]]; then
  echo "[4/4] Constructing reference-derived ground-truth alignments (minimap2 primary only)..."
  minimap2 -ax splice --junc-bed "${REF_BED}" -t "${THREADS}" "${REF_FA}" "${READS_FA}" \
    | samtools view -F 0x904 - > "${OUT_DIR}/primary_alignments.sam"
fi

echo "Baseline commands completed. Run RHC-GS across seeds (42 100 2024 2025 2026) via:"
echo "  python3 rhc_gs/refine_clusters.py --fasta ${READS_FA} --pred-all <clusters.txt> --work-dir <out> --seed 42"
