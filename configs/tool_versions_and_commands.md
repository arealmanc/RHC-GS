# Software Versions, Execution Commands, and Hyperparameters

This document records the exact software commits, versions, command-line flags,
hyperparameters, random seeds, and hardware specifications used for all
experiments reported in the manuscript *Refinement of High-Heterogeneity RNA
Clusters Using Deep Learning* (RHC-GS).

## 1. Upstream & Downstream Third-Party Tools

| Component | Version / Commit | Exact Command / Setting |
| :--- | :--- | :--- |
| GeLuster | commit `91ccb44` | `GeLuster -r reads.fasta -f fa -s {PacBio\|cDNA\|dRNA} -t 16 -o outdir` (default 3 iterations) |
| RATTLE | commit `a892888` | `rattle cluster -i reads.fastq -t 16 -o outdir`; `rattle cluster_summary -i reads.fastq -c clusters.out` |
| isONclust3 | `v0.3.0` | `isONclust3 --fastq reads.fastq --mode {pacbio\|ont} [--post-cluster] --outfolder outdir` |
| CARNAC-LR | commit `f33cc34` | `CARNAC-LR -f graph.txt -t 16 -o outdir` (default settings; failed to generate clusters on all six human/mouse benchmarks) |
| kbm2 (`wtdbg2`) | `v2.5` | `kbm2 -i c.fasta -d c.fasta -n 2000 -l 512 -t 16` |
| seq2vec | commit `18b2556` | `seq2vec -f c.fasta -o 4mers -k 4 -t 16` (136 canonical reverse-complement-collapsed 4-mers, L1-normalized) |
| minimap2 | `v2.26-r1175` | `minimap2 -ax splice --junc-bed ref.bed -t 16 ref.fa reads.fa` (human/mouse; primary SAM alignments only) and `-x splice -uf --secondary=no --junc-bed` (*P. trichocarpa*; highest-match `tp:A:P` PAF alignment per read) |
| abPOA | `v1.5.7` | `abpoa -m 0 -r 0` on up to 40 median-length reads per cluster (with reference-free `minimap2 -x map-ont -c --secondary=no` strand orientation via `--unstranded` on unstranded ONT cDNA libraries) |

## 2. RHC-GS Pipeline Hyperparameters

- **Candidate cluster threshold**: `> 5,000` reads (`--threshold 5000`); all clusters `<= 5,000` reads remain strictly untouched.
- **Overlap graph filtering (`rhc_gs/filter_alignments.py`)**:
  - Minimum overlap length $L_{\text{overlap}} \ge 512$ bp (set via `kbm2 -l 512`).
  - Maximum terminal overhang $L_{\text{overhang}} \le 256$ bp (`--max-overhang 256`), accepting full containments and valid dovetails.
  - Top-20 strongest overlap edges per query read (`--top-k 20`), self-alignments excluded, symmetrized into undirected edges (reciprocal pairs retained with multiplicity 2).
- **Node features**: 136 canonical L1-normalized 4-mer frequencies concatenated with min-max normalized undirected overlap-graph node degree scaled into `[0, 0.02]` via `(d_i - d_min) / [50 * (d_max - d_min)]` (`0` if `d_max == d_min`), yielding 137 dimensions total.
- **Stage 2: Per-cluster anchor discovery and Gate 1 (`rhc_gs/step14_gate1.py`, RAPIDS cuML `23.12.00`)**:
  - Pre-filter: retain candidate cluster intact immediately if non-isolated nodes `< 500` or overlap edges `< 500` (`--min-non-iso 500`).
  - Inverse-degree sampling without replacement ($P(R_i) \propto 1/d_i$ for $d_i > 0$) of $N_s = \min(N_{\max}, n_{\text{non-iso}})$ reads, where $N_{\max} = 10{,}000$ for clusters with `< 100,000` reads and $N_{\max} = 25{,}000$ for clusters with `>= 100,000` reads.
  - UMAP: `n_components=2`, `n_neighbors=15`, `min_dist=0.1` (cuML defaults).
  - HDBSCAN: `min_cluster_size = max(50, min(200, int(0.02 * N_s)))`, with cuML default `min_samples = min_cluster_size`.
  - Repeat selection: 3 independent anchor-sampling and UMAP/HDBSCAN replicates per candidate cluster (`--n-repeats 3`), selecting the multi-cluster partition with the highest Euclidean silhouette score over non-noise anchors.
  - **Gate 1 (reference-free)**: accept candidate for Stage 3 iff `k >= 2` sub-clusters, Euclidean silhouette `S >= 0.45`, and secondary anchor fraction `>= 0.05` (5%).
- **Stage 3: Per-cluster GraphSAGE and Gate 2 (`rhc_gs/step5_graphsage_gate2.py`, PyTorch `2.3.0` / PyG `2.5.3`)**:
  - Architecture: two `SAGEConv` layers (mean aggregation, hidden width `max((in_channels + out_channels) // 2, 64)`) followed by two fully connected layers with ReLU and dropout `0.2`.
  - Training: `NeighborSampler(sizes=[25, 25])`, mini-batch size `min(256, max(16, len(train_idx) // 10))`, Adam optimizer (`lr=0.005`), 15 epochs, negative log-likelihood loss.
  - Inference: `NeighborSampler(sizes=[50])`, batch size `8192`.
  - **Gate 2 (reference-free)**: commit refined sub-clusters iff `k_out >= 2`, final secondary read fraction `>= 0.03` (3%), overlap-graph intra-cluster edge fraction `>= 0.90`, and Newman-Girvan modularity `Q >= 0.30`.
  - **Optional flags**: `--classifier {graphsage,mlp}` (default `graphsage`; selects either two-layer GraphSAGE or a capacity-matched gated MLP sharing identical anchors and Gate 2) and `--min-conn-frac` (default `0.0`; optional minimum non-isolated fraction threshold).
- **Evaluation (`rhc_gs/evaluate.py`)**: All unclustered or quality-filtered mapped reads (`pred_id == -1`) are encoded as unique singleton clusters prior to contingency-matrix and pair-counting metric calculation so that complete-dataset denominators remain fixed across upstream tools without pooling unrelated unclustered reads into a single cluster.

## 3. Ablation, Downstream Evaluation & Random Seeds

- **Five independent random seeds (primary benchmarks)**: `42`, `100`, `2024`, `2025`, `2026` (propagated across Python `random`, NumPy, cuML UMAP, and PyTorch/CUDA).
- **Controlled component ablation (`scripts/run_ablation.py`, seed `42`)**: All five variants (`Full RHC-GS`, capacity-matched 4-layer `MLP-only`, 30-iteration clamped `LPA-only`, `w/o Step-4 node degree` using 136-dim 4-mer features, and ungated `w/o Gate 2`) are evaluated on identical fixed per-cluster Step 3 Gate 1 anchor caches generated from the main per-cluster `kbm2` overlap graphs and 4-mer vectors.
- **Downstream gene expression quantification (`scripts/downstream_quantification.py`, seed `42`)**: Uses 1-to-1 primary-cluster abundance (`est_max`, the largest predicted cluster dominated by each gene) as the primary metric to penalize cluster fragmentation without reference-guided merging; locus-summed abundance (`Sum_*`) is additionally recorded for completeness.
- **Reference workstation**: Intel Core i7-14700KF (16 CPU threads allocated), 64 GB RAM, NVIDIA GeForce RTX 4060 Ti (16 GB VRAM), Ubuntu 20.04.6 LTS.
