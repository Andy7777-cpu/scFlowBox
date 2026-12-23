# SciPlex3 held-out drug experiment

The scripts reproduce the scFlowBox V9 training and evaluation protocol from
prepared inputs. Run the commands below from the repository root in the Python
environment described in the main README. A GPU is recommended. The expression
matrix alone uses about 1.1 GiB in float32, and PCA, copies and model buffers
require additional memory.

## Inputs

Provide the following three files in a directory such as `data/sciplex3`.
The repository does not include the processed expression matrix, exact drug
fingerprints, split manifest, or pretrained SciPlex3 weights. Recreating a
different set of 500 genes, molecular fingerprints or drug splits can change
the results. The original cell pool used to select the 500 genes is unknown.

| Filename | Required contents |
| --- | --- |
| `sciplex3_500genes_log1p.h5ad` | AnnData with log1p expression in `X`. The study used 572,853 cells and 500 genes. Keep the original cell and gene order. |
| `drug_ecfp1024.npz` | One nonnegative numeric vector of length 1,024 per treated drug. Use the exact drug identifiers from the expression data as keys. No control fingerprint is needed. |
| `sciplex_splits6_10_meta.json` | JSON with a `splits` object keyed by the strings `"6"` through `"10"`. Each entry holds an `ood_drugs` list with all drug identifiers to withhold. Use `--metadata PATH` for a manifest outside the data directory. |

The AnnData `obs` columns are `cell_line` (A549, K562 or MCF7), `drug`, `dose_val`
(numeric dose in nM), `control` (boolean or 0/1) and `condition` (a unique
identifier for each cell line, drug and dose). Give each vehicle population a
separate condition ID by cell line. Each cell line needs more than 200 control
cells. The encoder uses the continuous log dose and the nearest of 10, 100,
1,000 and 10,000 nM for the indicator features.

Splits 6–9 hold out four non-overlapping sets of 47 drugs. Split 10 holds out
nine prespecified drugs, repeating 83 treatment conditions from the other four
test sets. Each split excludes the selected drugs at all doses in all cell lines.
For each cell line the script reserves 200 vehicle cells for prediction. It fits
expression PCA on up to 80,000 training cells, and fingerprint standardization
and PCA on training drugs. The 75 conditioning features comprise 64 fingerprint
components, one scaled log dose, four dose indicators, three cell line
indicators and three dose-by-cell-line interactions.

## Train and evaluate

```bash
for split in 6 7 8 9 10; do
    python experiments/revision/train_sciplex3.py \
        --data-dir data/sciplex3 --output-dir results/sciplex3 \
        --split "$split" --seeds 1 2 || exit 1
done
python experiments/revision/summarize_sciplex3.py --output-dir results/sciplex3
```

Each update samples eight conditions and 32 control–treated pairs per condition,
with controls matched by cell line. The model uses contrastive supervision and
adaptive gating. Separate gate and endpoint penalties are disabled. After 4,000
updates the script evaluates the exponential moving average of model parameters
with 80 Euler integration steps. It writes scores at the final update and does
not save a checkpoint.

To check preprocessing alone, use `--check-data` and omit the output directory.
To test the data path and a short training run before launching the full study,
use a separate output directory. The limit affects evaluation only. This run
still loads the full input, fits PCA and compiles the model.

```bash
python experiments/revision/train_sciplex3.py \
    --data-dir data/sciplex3 --output-dir results/sciplex3_smoke \
    --split 6 --seeds 1 --steps 2 --limit 2
```

## Results and aggregation

Each split and seed produces three CSVs. Files with the same run tag are
replaced on rerun.

- `conv_*.csv` contains condition-level distribution, feature variation and
  response scores. MMD is the squared empirical RBF discrepancy without an
  additional scale factor.
- `official_*.csv` contains gene-space metrics implemented here following
  [Systema](https://github.com/mlbio-epfl/systema). `corr_all` uses a training
  control reference. `corr_all_allpert` and `corr_20de_allpert` use the unweighted
  mean of training perturbation centroids for that cell line. The selected
  genes are ranked by absolute observed change from the training controls.
- `ca_*.csv` compares conditional centroids within each cell line. At least two
  scored conditions per line are needed. A limited smoke run can have no valid
  centroid comparisons.

The summary command requires both seeds and exactly 535, 534, 525, 531 and 83
test records for splits 6–10, respectively. It writes `sciplex3_summary.csv`
for splits 6–9, split 10 and all five splits. Per-condition scores are averaged
over seeds within split, then pooled over the condition–split records. There
are 2,208 records for 2,125 unique conditions. Centroid accuracy is averaged
over seeds and cell lines within split, then over splits with equal weights.
The script reports scFlowBox results only. Relative changes require a separate
baseline evaluated on the same data and splits.
