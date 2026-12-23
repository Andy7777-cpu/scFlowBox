# Norman2019 genetic perturbation experiments

Run these commands from the repository root after installing the dependencies in
[the environment guide](../../environments/README.md). Training uses JAX, Flax
and Optax, with the model and trainer in [scflowbox/gf0415.py](../../scflowbox/gf0415.py).
AnnData, NumPy, SciPy and pandas handle the split files and evaluation.
A GPU is recommended for the full benchmark.

## Required inputs

Start with the prepared Norman2019 splits described in Supplementary Section S2.1.
The processed H5ADs, exact split manifests and pretrained weights are not bundled.
For each split index `k` from 0 to 4, supply two files in the same directory.

- `adata_train_pca_50_split_{k}.h5ad` contains training controls and perturbations.
- `adata_test_pca_50_split_{k}.h5ad` contains the reserved controls and held-out perturbations.

Replace `{k}` with the integer index. The split indices correspond to GEARS
simulation seeds 1 through 5. Keep the same unique gene IDs in the same order
in both files. Use the expression values and normalization from the processed
dataset. Fit PCA on the training cells only, and use that basis and training
mean for both sets. The loader checks schema and condition overlap. It cannot
establish how the PCA basis or control pool was prepared.

| Field | Contents |
| --- | --- |
| Both `X` | Cell-by-gene expression matrix, dense or sparse |
| Both `obs["condition"]` | `ctrl`, `GENE+ctrl`, `ctrl+GENE`, or `GENE1+GENE2` |
| Both `obsm["X_pca"]` | Cell-by-PC scores, 50 columns for the benchmark |
| Train `var["gene_name"]` | Symbols matching the condition labels |
| Train `varm["PCs"]`, `varm["X_mean"]` | Gene-by-PC loadings and training mean per gene |
| Test `uns["rank_genes_groups_cov_all"]` | Gene IDs ranked by perturbation, keyed by condition, for DEG50 |
| Test `obs["condition_name"]`, `uns["top_non_dropout_de_20"]` | Optional mapping from condition to the list of 20 response genes |

The study used 500 held-out control cells. The loader samples at most 500 test
controls without replacement using seed 1. An absent test control pool stops
the run. Each pair is grouped by how many targets were perturbed **individually**
in training. The model's target indicators use all training perturbations,
including pairs. Differential expression rankings are used only in evaluation.

## Run V9

Validate the input and run one split with the two training seeds.

```bash
python experiments/revision/norman.py --data-dir data/norman2019 --split 0 --check-data
python experiments/revision/norman.py --data-dir data/norman2019 \
    --output-dir results/norman_single --split 0 --seeds 1 2 --variants V9 --save-predictions
```

For a short integration check use `--steps 2 --seeds 1` in a fresh output
directory. This changes the training schedule. Evaluation still covers the
whole split. To run all five splits and collect the benchmark metrics, use

```bash
for split in 0 1 2 3 4; do
    python experiments/revision/norman.py --data-dir data/norman2019 \
        --output-dir results/norman2019 --split "$split" --seeds 1 2 --variants V9 || exit 1
done
python experiments/revision/summarize_norman.py --output-dir results/norman2019 \
    > results/norman2019/summary.csv
```

The default schedule uses 4,000 updates with eight conditions and 32 pairs
per condition per update. The base learning rate warms up to 0.0005 over
300 updates and then decays with a cosine schedule. Parameter averaging uses
decay 0.995 after the first 300 updates. Evaluation integrates 80 Euler steps.

## Ablations

Pass the same list of variants to both commands, for example
`--variants V1 V3 V9`. Each training job writes a new
`split{k}_{variant}_seed{seed}` directory and refuses to overwrite a prior run.

| Paper variant | Archived recipe | Potential and contrastive loss | Gate penalty | Endpoint integration in training |
| --- | --- | --- | --- | --- |
| V1 | FM_only | Off | Off | Off |
| V2 | FM_End | Off | Off | 2 steps |
| V3 | Pot_woEnd | On | On | Off |
| V4 | Full_R2 | On | On | 2 steps |
| V5 | Full_R4 | On | On | 4 steps |
| V6 | Full_woGateReg | On | Off | 2 steps |
| V9 | Pot_woGateReg | On | Off | Off |

Every variant uses flow matching. Disabling the gate penalty leaves adaptive
gating active whenever the potential branch is enabled. In the archived
training step, variants without a gate penalty pass zero gate summary statistics
to the dynamic threshold update. This convention is preserved. V7 (no
contrastive loss) and V8 (fixed guidance settings) have no training recipes
in the supplied archive and are omitted.

## Outputs and comparability

- `params.msgpack` contains the inference parameter tree in Flax serialization
  format. `inference.json` records condition order, state dimensions, the
  integration budget and the final guidance cap. Keep the input split for
  reconstruction of training PCA features. The optimizer state is omitted.
- `metrics.csv` gives distribution metrics and mean-response correlations.
  The DEG50 routine falls back to all genes if no ranked entries match.
  Inspect `deg50_n` before comparing results.
- `systema.csv` gives gene-space scores using training control and mean
  perturbation references. `deg20_rule` records whether the 20 annotated
  genes matched or were selected by absolute observed change.
- `ca.csv` reports pairwise centroid accuracy in gene and PCA space for groups
  of at least two conditions. The summary averages per-condition metrics over
  seeds before pooling condition-split records. It averages gene-space CA over
  seeds and then equally across eligible splits. Undefined scores are missing.
- `timing.json` records the first update including compilation, the mean wall
  time of subsequent training updates and the recipe name. Optional
  `--bench-steps 200` separately measures 200 synchronized updates on a fixed
  batch after ten warmups. Those updates do not change the evaluated weights.
- `--save-predictions` adds `predictions.npz` with `conditions`, `controls`
  and `states` in condition-by-cell-by-PC order.

The archived full evaluation driver was unavailable. This release uses the
available split-level metric routines and derives condition groups from
the two H5ADs. Within each group, conditions are sorted before assigning
subsampling seeds. The PCA energy distance, squared RBF MMD and DEG50 energy
distance use at most 256 cells per population. Full decoded energy distance
uses up to 192. Differences in condition order, preprocessing, gene annotations
or sampling can affect the scores. Exact agreement with the paper has not
been verified. Only scFlowBox variants are run by these commands.
