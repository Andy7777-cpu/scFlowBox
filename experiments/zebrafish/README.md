# Zebrafish · revised analysis

This workflow runs one model per held-out perturbation and developmental stage.
It averages **predicted aligned states for the same source cell** at updates
1,500 through 5,100 in increments of 300. All 13 snapshots have equal weight.
Report training seed 42 and the sensitivity run with seed 2 separately. The
averaging rule was chosen after inspecting seed 42 test results. Both runs use
the same eight holdouts, so the repeat measures sensitivity to initialization
and sampling on those conditions.

## Inputs

Use the processed ZSCAPE zebrafish dataset (GEO **GSE202639**) in H5AD format.
The study used 2,686,684 cells from 76 conditions. Reproducing the numerical
results depends on the original preprocessing, alignment and row order. This
repository does not distribute the processed matrix or study checkpoints.
The provenance of the original alignment reference could not be verified.
The following columns and arrays are required.

| Field | Meaning |
| --- | --- |
| `obs_names` | Unique stable cell IDs |
| `obs["condition"]` | Two gene identifiers and hours post-fertilization, separated by underscores, e.g. `mafba_control_18` |
| `obs["is_control"]` | Boolean or 0/1 indicator of a true control cell. A single-gene condition containing `control` is still perturbed. |
| `obsm["X_aligned"]` | Finite cells × 100 matrix in one shared coordinate system |
| `uns["aligned_features"]` | Optional ordered names for an unlabelled matrix. DataFrame columns take precedence. |

For unnamed axes the training script uses positional IDs. Use the exact same
input across all runs. Positional names cannot detect a reordered or refitted
basis. The expression feature names in `var_names` describe a different space.

## Run from the repository root

Analysis of NPZ files requires NumPy and SciPy. Reading H5AD also requires
AnnData. Training uses the repository's JAX, Flax and Optax environment. Allow
space for 17 model checkpoints per condition plus the 13 prediction files.
Use a new output directory per seed. Existing prediction files are protected
against accidental replacement.

```bash
set -e
data=data/zebrafish_processed.h5ad
seed=42
run=outputs/zebrafish/seed_${seed}
for cond in cdx4_cdx1a_36 epha4a_control_48 hgfa_control_72 mafba_control_18 \
            mafba_control_24 noto_control_18 noto_control_24 noto_control_36
do
  python -m experiments.zebrafish.train --data "$data" --condition "$cond" \
    --seed "$seed" --source-seed 123 --output "$run"
done
python -m experiments.zebrafish.analyze average --root "$run/snapshots" \
  --output "$run/averaged" --seed "$seed"
python -m experiments.zebrafish.analyze evaluate --predictions "$run/averaged" \
  --truth "$run/truth" --output "$run/scores.csv" --seed "$seed"
```

Repeat with `seed=2` while keeping the source sampling seed fixed. The example
uses 123, the prediction sampling default in the repository's legacy exporter.
An older description gives 42. Verify the source IDs against your original
manifest before comparing numbers. The command requires an explicit choice.

The trainer excludes the target condition before sampling. One update draws
eight pairs from one perturbation and the matching stage's controls, falling
back to pooled training controls if necessary. Other developmental stages of
the same perturbation remain eligible. For prediction, controls are sampled
without replacement from the target stage, using the observed target count.
These controls also belong to the training pool. Training stops at 5,100
updates without held-out scoring or early stopping. The model keeps the
adaptive gate and contrastive objective. The trainer returns zero for the
endpoint alignment loss and gate regularizer while retaining gate statistics.
The base trainer may still log auxiliary weights for these disabled terms.

This entry point reconstructs the revised V9 procedure with the existing
model. It uses 300-update training chunks and predicts immediately with the
live guidance cap at each selected step, using 100 Euler steps. Earlier
exporters reloaded saved checkpoints, whose state may omit the dynamic cap.
This difference and source sampling can affect numerical agreement. The
older early-stopping scripts remain available for legacy experiments.

## Analyze existing predictions

All NPZ files must contain numeric arrays and Unicode strings that load with
`allow_pickle=False`. The default layout is shown below.

| Relative path | Required keys |
| --- | --- |
| `snapshots/<condition>/iter001500.npz` and each subsequent snapshot | `condition`, `train_seed`, `iteration`, `source_cell_id`, `aligned_features`, `X_aligned` |
| `truth/<condition>.npz` | `condition`, `cell_id`, `source_cell_id`, `aligned_features`, `X_aligned` |
| `averaged/<condition>.npz` | The snapshot fields with `iterations` replacing `iteration` |

Each truth file contains the observed perturbed cells and the independent
ordered list of expected starting controls. Observed and predicted cells
are compared as populations. Only predictions across checkpoints are paired.
The analysis rejects missing steps, mismatched conditions, training seeds,
cell IDs or axes, duplicate IDs and nonfinite values. It accumulates in
float64 and stores the resulting means in float32.

For H5AD snapshots add `--h5ad` to `average`. Point `--root` to the directory
containing `iter001500/scflowbox/<condition>/flowbox_best_pred_<condition>.h5ad`
and the remaining iteration folders. Supply `obs["condition"]`,
`obs["source_cell_id"]`, `obsm["X_aligned"]`, column labels or
`uns["aligned_features"]`, and `uns["zc_export"]` with `iteration` and
`train_seed`. Legacy exports with only generated row numbers need a verified
source manifest or a fresh export. The analysis cannot infer cell identity
from row numbers.

## Metrics and checks

The CSV reports twice the squared centroid distance (`E_sq`), Euclidean
centroid distance (`endpoint_l2`), aligned RMSE and empirical energy distance
(`E_l2`) with self-pairs. Only energy distance uses subsampling, up to 2,000
cells per population with seeds 42 and 43. Pass `--limit 0` to use all cells
at quadratic time cost. The final row gives unweighted condition means and
centroid accuracy over 56 ordered comparisons. Ties score zero. Stage
differences can contribute to this accuracy.

This subset of metrics does not reproduce the full benchmark tables. The
original aligned-space MMD, reference profiles, feature ranking and cell-type
transfer pipeline would also be needed. The synthetic checks below cover
averaging, split exclusion and scoring. No study data are needed for them.

```bash
python -m unittest discover -s tests -p 'test_zebrafish.py' -v
```
