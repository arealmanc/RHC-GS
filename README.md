# RHC-GS: Refinement of High-Heterogeneity RNA Clusters Using Deep Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**RHC-GS** is a reference-free, per-cluster post-hoc refiner for long-read RNA-seq
clustering outputs (e.g., **GeLuster**, **RATTLE**, and **isONclust3**). It inspects
initial clusters exceeding a user-defined size threshold (default: `> 5,000` reads),
identifies putative multi-gene structure using inverse-degree-sampled 4-mer embeddings
(**RAPIDS cuML UMAP + HDBSCAN**), propagates pseudo-labels across each cluster's
sequence-overlap graph with an inductive two-layer **GraphSAGE** classifier, and commits
only splits passing two reference-free heterogeneity gates (**Gate 1** silhouette
filtering and **Gate 2** overlap-graph intra-cluster edge retention and Newman-Girvan
modularity). Clusters at or below the threshold and clusters failing either gate remain
unchanged.

---

## Repository Structure

```text
RHC-GS/
├── rhc_gs/                            # Core RHC-GS package
│   ├── __init__.py
│   ├── refine_clusters.py             # End-to-end CLI pipeline (Stages 0-4)
│   ├── filter_alignments.py           # Overlap-graph filter (L_overlap, L_overhang, top-k)
│   ├── step14_gate1.py                # Degree-aware sampling + UMAP/HDBSCAN + Gate 1
│   ├── step5_graphsage_gate2.py       # 2-layer GraphSAGE propagation + Gate 2
│   └── evaluate.py                    # Unified global contingency-matrix evaluator
├── scripts/                           # Benchmarking and downstream analysis scripts
│   ├── run_baselines.sh               # Upstream GeLuster, RATTLE, isONclust3, minimap2 commands
│   ├── generate_sim_ont_300k.py       # Deterministic Sim-ONT-300k benchmark generator
│   ├── run_ablation.py                # Component ablation runner (MLP, LPA, no-Step-4-degree, ungated)
│   ├── downstream_quantification.py   # Reference-free 1-to-1 gene expression quantification
│   └── downstream_consensus.py        # Reference-free abPOA consensus reconstruction
├── results/                           # Benchmark summary CSV/JSON/TSV tables (21 files)
├── example_data/                      # Small Sim-ONT-300k test subset (4,450 reads, ~1.5 MB)
│   ├── reads.fasta.gz
│   ├── initial_clusters.txt
│   ├── real-all.txt
│   └── README.md
├── configs/
│   └── tool_versions_and_commands.md  # Software versions, commits, flags, seeds, and hardware
├── environment_rapids.yml             # Conda spec for Stage 2 (RAPIDS cuML 23.12)
├── environment_pytorch.yml            # Conda spec for Stage 3 (PyTorch 2.3 + PyG 2.5.3)
├── requirements.txt                   # CPU requirements for evaluation and downstream scripts
├── CITATION.cff
└── LICENSE                            # MIT License
```

---

## Installation

### 1. External Sequence Tools (`kbm2` and `seq2vec`)

Install `kbm2` (from [wtdbg2 v2.5](https://github.com/ruanjue/wtdbg2)) and
`seq2vec` (from [seq2vec commit `18b2556`](https://github.com/anuradhawick/seq2vec))
and either place them on your `PATH` or supply their locations via CLI flags
(`--kbm2`, `--seq2vec`) or environment variables (`RHC_GS_KBM2`, `RHC_GS_SEQ2VEC`):

```bash
# kbm2 (wtdbg2 v2.5)
git clone https://github.com/ruanjue/wtdbg2.git
cd wtdbg2 && make kbm2

# seq2vec (canonical 4-mer frequency vectors)
git clone https://github.com/anuradhawick/seq2vec.git
cd seq2vec && mkdir build && cd build && cmake .. && make
```

### 2. Python Environments

RHC-GS uses two isolated Conda environments so RAPIDS cuML (`23.12`) and
PyTorch Geometric (`2.5.3`) never conflict:

```bash
conda env create -f environment_rapids.yml
conda env create -f environment_pytorch.yml
```

If you only want to run the evaluation, simulation, and downstream analysis scripts
without GPU dependencies, a single lightweight CPU Python environment suffices:

```bash
pip install -r requirements.txt
```

---

## Quick Start

### Example Run (`example_data/`)

`example_data/` contains 4,450 reads (~1.5 MB) sampled from three GeLuster
clusters of `Sim-ONT-300k`: a 5-gene HLA Class I paralog cluster (`Cluster 34`,
2,500 reads), a single-gene `PTMA` control (`Cluster 473`, 1,500 reads), and a
small `ESPN` background cluster (`Cluster 86`, 450 reads).

```bash
python rhc_gs/refine_clusters.py \
  --fasta example_data/reads.fasta.gz \
  --pred-all example_data/initial_clusters.txt \
  --real-all example_data/real-all.txt \
  --work-dir ./demo_out \
  --threshold 1000 \
  --min-non-iso 300 \
  --threads 8 \
  --seed 42 \
  --kbm2 /path/to/kbm2 \
  --seq2vec /path/to/seq2vec \
  --rapids-python /path/to/envs/rhc-gs-rapids/bin/python \
  --torch-python /path/to/envs/rhc-gs-pytorch/bin/python
```

On a single GPU (~10 s runtime), `Cluster 34` is split into 5 gene-level clusters
(`Q = 0.792`, `intra_E = 1.000`), `Cluster 473` is kept intact (`Q = 0.000`), and
complete-scope accuracy increases from ARI `45.82%` / F1 `73.54%` (`3` clusters)
to ARI `98.95%` / F1 `99.28%` (`7` clusters). Omit `--real-all` to run without
reference labels.

### Reference-Free Refinement (Production Mode)

RHC-GS requires **no reference genome or gene annotations**. Given a long-read FASTA
file (`.fasta` or `.fasta.gz`) and an initial clustering file (two whitespace-separated
columns: `read_id cluster_id`, with `-1` denoting unclustered reads):

```bash
python rhc_gs/refine_clusters.py \
  --fasta reads.fasta \
  --pred-all initial_clusters.txt \
  --work-dir ./rhc_gs_out \
  --threshold 5000 \
  --threads 16 \
  --seed 42 \
  --kbm2 /path/to/kbm2 \
  --seq2vec /path/to/seq2vec \
  --rapids-python /path/to/envs/rhc-gs-rapids/bin/python \
  --torch-python /path/to/envs/rhc-gs-pytorch/bin/python
```

The refined complete clustering is written to:

```text
./rhc_gs_out/refined_complete_clusters.txt
```

Per-cluster Gate 1 and Gate 2 diagnostics plus stage timings and peak memory usage are
saved to `./rhc_gs_out/gated_summary.json`.

#### Optional Fast ONT Mode (`--classifier mlp`)

On error-prone ONT libraries where spurious inter-gene overlap edges can attenuate
two-hop graph neighbor averaging, you can replace GraphSAGE propagation in Stage 3
with a capacity-matched gated feature-only MLP (`--classifier mlp`) while retaining
the exact same overlap-graph anchors and Gate 2 modularity check. To skip refinement
on sparsely bridged overlap graphs, optionally set `--min-conn-frac` (default `0.0`).

### Benchmark Mode (with Ground-Truth Evaluation)

To additionally compute unified **Selected `>5,000`** and **Complete** evaluation
metrics (C-score, V-measure, ARI, FMI, Precision, Recall, F1-score; with any
unclustered or quality-filtered mapped reads `-1` encoded as unique singleton
clusters so complete-dataset denominators stay identical without pooling
unrelated reads), pass `--real-all`:

```bash
python rhc_gs/refine_clusters.py \
  --fasta reads.fasta \
  --pred-all initial_clusters.txt \
  --real-all real-all.txt \
  --work-dir ./rhc_gs_out \
  --threshold 5000 \
  --seed 42
```

You can also evaluate any baseline vs. refined clustering pair directly:

```bash
python rhc_gs/evaluate.py \
  --real real-all.txt \
  --baseline initial_clusters.txt \
  --refined ./rhc_gs_out/refined_complete_clusters.txt \
  --threshold 5000
```

---

## Benchmark Results

Benchmark summary CSV/JSON/TSV tables across the 8 datasets (27 dataset-tool
runs, 5 random seeds: `42, 100, 2024, 2025, 2026`) are included in `results/`.

---

## Benchmark Datasets & Precomputed Outputs

All sequencing datasets are publicly available via NCBI SRA / ENA (or reproducible
via `scripts/generate_sim_ont_300k.py`). All 8 ground-truth gene-label files
(`ground_truth_labels_all8.tar.gz`) and all 27 pre- and post-refinement
clusterings (`initial_clusters_all27.tar.gz` and
`refined_clusters_seed42_all27.tar.gz`, `seed 42`) are attached as release assets
in [GitHub Releases (`v1.0.0`)](https://github.com/arealmanc/RHC-GS/releases/tag/v1.0.0).

| Dataset | Species | Sequencing Platform | Reads | Reference Genes | Access / Source |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `SRR23347361` | *Homo sapiens* | PacBio Iso-Seq | 1,662,081 | 19,506 | NCBI SRA |
| `SRR14181741` | *Homo sapiens* | ONT cDNA | 1,705,184 | 21,658 | NCBI SRA |
| `ERR4837070` | *Homo sapiens* | ONT Direct RNA | 1,890,698 | 16,550 | ENA |
| `ERR2401483` | *Mus musculus* | ONT cDNA | 1,256,967 | 31,079 | ENA |
| `ERR2680375` | *Mus musculus* | ONT cDNA | 571,098 | 17,429 | ENA |
| `ERR2680377` | *Mus musculus* | ONT cDNA | 1,267,830 | 38,022 | ENA |
| `Sim-ONT-300k` | Simulated (*H. sapiens* RefSeq) | Simulated ONT (~6.5% err) | 278,590 | 517 | `scripts/generate_sim_ont_300k.py` |
| `SRR37518763` | *Populus trichocarpa* | PacBio Revio Iso-Seq | 589,781 | 16,407 | NCBI SRA |

Exact upstream clustering commands (GeLuster, RATTLE, isONclust3) and `minimap2` ground-truth
labeling commands are provided in [`scripts/run_baselines.sh`](scripts/run_baselines.sh) and
[`configs/tool_versions_and_commands.md`](configs/tool_versions_and_commands.md).

---

## Citation

If you use RHC-GS in your research, please cite:

> Liu H, Wang Y, Nie J, Wang M. *Refinement of High-Heterogeneity RNA Clusters Using
> Deep Learning*. BMC Bioinformatics (2026).

See [`CITATION.cff`](CITATION.cff) for structured citation metadata.

---

## License

This project is released under the [MIT License](LICENSE).
