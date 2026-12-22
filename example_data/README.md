# Example Data (`Sim-ONT-300k` Subset)

This small test dataset (~1.5 MB) contains 4,450 ONT cDNA reads sampled
(`seed=42`) from three GeLuster clusters of the `Sim-ONT-300k` benchmark:

| Initial Cluster ID | Reads | Ground-Truth Composition | Expected RHC-GS Action (`--threshold 1000`) |
| :---: | ---: | :--- | :--- |
| `34` | 2,500 | Five human HLA Class I paralogs (`HLA-A`, `HLA-B`, `HLA-C`, `HLA-E`, `HLA-F`) merged by GeLuster | Split into 5 gene-level clusters (`intra_E = 1.000`, `Q = 0.792`) |
| `473` | 1,500 | Single-gene high-expression control (`PTMA`, 100% purity) | Keep intact (`Q = 0.000`) |
| `86` | 450 | Small background gene cluster (`ESPN`, `<= 1,000` reads) | Untouched (below threshold) |

## Files

- `reads.fasta.gz` (1.37 MB): Gzip-compressed FASTA reads.
- `initial_clusters.txt` (65 KB): Initial GeLuster cluster assignments (`read_id cluster_id`).
- `real-all.txt` (64 KB): Ground-truth gene IDs (`read_id gene_id`) for optional post-hoc evaluation.

## Example Command

```bash
python rhc_gs/refine_clusters.py \
  --fasta example_data/reads.fasta.gz \
  --pred-all example_data/initial_clusters.txt \
  --real-all example_data/real-all.txt \
  --work-dir ./demo_out \
  --threshold 1000 \
  --min-non-iso 300 \
  --threads 8 \
  --seed 42
```

Expected output (`seed 42`):
- **Accepted splits**: `1/2` (`Cluster 34` split into 5 clusters; `Cluster 473` kept intact)
- **Selected `>1,000` scope**: ARI `40.09% -> 98.85%`, VM `57.07% -> 97.53%`, F1 `69.66% -> 99.20%` (`2 -> 6` clusters)
- **Complete scope (4,450 reads)**: ARI `45.82% -> 98.95%`, VM `67.33% -> 97.98%`, F1 `73.54% -> 99.28%` (`3 -> 7` clusters)
