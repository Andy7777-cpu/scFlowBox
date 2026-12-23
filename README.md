# scFlowBox

**Potential-guided conditional flow matching for single-cell perturbation response modeling**

**Software 1.1.0** · [Quick start](#install-and-run) · [Results](#selected-results) · [Experiments](#experiments) · [H5AD data](#study-data) · [Reproducibility](docs/reproducibility.md)

scFlowBox predicts how a perturbation changes both the **location** and the
**shape** of a cell population. Starting from control cells, it combines a
conditional velocity with a learned correction. The model projects the gradient of a learned
potential, then uses an adaptive gate to weight each projected feature.

![scFlowBox workflow from control cells and perturbation inputs to a predicted population, with a closer view of controlled potential guidance.](docs/figures/overview.png)

<details>
<summary><strong>Explore the model architecture</strong></summary>

The blue branch combines features from velocity blocks 1, 2 and 4. The
purple branch computes and projects the potential gradient. The green branch
gates the correction before decoding. The dashed arrow follows the next
Euler step during prediction.

![Architecture diagram showing the shared encoder, multi-layer feature fusion, conditional potential, adaptive gate and velocity decoder.](docs/figures/architecture.png)

[Model implementation](scflowbox/gf0415.py) · [Training step](experiments/revision/train_step.py)

</details>

## Selected results

These plots show the study results. The [quick example](examples/README.md)
uses synthetic data.

[Full-resolution figures](docs/figures) · [Figure and table guide](experiments/figure_provenance.md)

### How performance varies across perturbations

On **SciPlex3**, scFlowBox reduced energy distance by **54.3%** relative
to CellFlow across splits 6–10. On **Norman2019**, the result depended on
whether either gene in a held-out pair had been perturbed individually
during training. On **Zebrafish**, scFlowBox had higher centroid accuracy
but also higher energy distance.

![Four radar plots comparing scFlowBox with CellFlow on two Norman2019 gene-pair subsets, SciPlex3 and Zebrafish.](docs/figures/radars.png)

**Reading the radars.** Farther from the center means better performance
on each axis. Percentages show the change in the original metric relative
to CellFlow. For an error metric marked ↓, a negative change is favorable.
The Norman2019 comparison uses CellFlow retrained with ESM-2 features.

<details>
<summary><strong>Unseen genes and held-out drugs</strong> · four additional test settings</summary>

When neither gene in a pair had been perturbed individually during training,
CellFlow had higher centroid accuracy than scFlowBox (0.656 versus 0.516).
On SciPlex3, scFlowBox had lower energy distance in both the pooled splits
6–9 and the out-of-distribution split 10.

![Additional radar plots for unseen single genes, gene pairs with neither target seen individually, SciPlex3 splits 6–9 and split 10.](docs/figures/subsets.png)

</details>

<details>
<summary><strong>SciPlex3</strong> · drug response across three cell lines</summary>

Across splits 6–10, scFlowBox had the lowest energy distance (0.157) and
MMD (0.016) among the six methods in the upper row. In the lower row,
kNN-ECFP had the highest centroid accuracy (0.577).

![SciPlex3 bar charts showing distributional errors, variation across cells, response correlations, RMSE and centroid accuracy.](docs/figures/sciplex3.png)

[Run the SciPlex3 analysis](experiments/revision/README_sciplex3.md)

</details>

<details>
<summary><strong>Zebrafish</strong> · eight held-out perturbation and stage combinations</summary>

Centroid accuracy was 0.929 for scFlowBox and 0.911 for CellFlow. Energy
distance was 0.329 and 0.283, respectively. Differences between developmental
stages may help distinguish the conditions.

![Zebrafish bar charts comparing aligned-space errors, response correlations and centroid accuracy across eight held-out combinations.](docs/figures/zebrafish.png)

[Run the Zebrafish analysis](experiments/zebrafish/README.md)

</details>

### Population shift and shape

For **FOXL2** and **JUN**, scFlowBox had the lowest shift and shape errors
among the five methods shown. For **CDKN1B**, CellFlow predicted the population
mean more closely, while scFlowBox better matched the centered distribution.

![Observed and predicted Norman2019 cell populations for FOXL2, JUN and CDKN1B across ridge regression, MLP, CellFlow, STATE and scFlowBox.](docs/figures/norman.png)

Gray points show control cells, black points show observed perturbed cells
and colors identify predictions. The plots show two principal components.
Both errors use all 50 components.

### How guidance changes the velocity

Blue and green arrows show the predicted velocities before and after
guidance. The purple correction connects their tips at the same scale.
The dashed insets show direction only. These arrows represent model
predictions for individual cells. The experiment measured populations
without paired cell trajectories.

![Potential fields and velocity corrections for ARID1A, DUSP9, PRDM1 and SPI1 on Norman2019.](docs/figures/guidance.png)

<details>
<summary><strong>Potential scores</strong> · control and perturbed cells for the same four genes</summary>

Median scores were lower in perturbed cells for all four examples.
The contrastive objective allows either group to have the higher score.
Open circles mark the medians and thick lines span the interquartile ranges.

![Potential score densities and individual cells for the four conditions, with controls in gray and perturbed cells in red.](docs/figures/scores.png)

</details>

## Install and run

Use Python 3.12 for the tested Linux CPU setup. From a terminal with Conda,
run the following commands. The example includes its own data and needs no GPU.

```bash
git clone https://github.com/Andy7777-cpu/scFlowBox.git
cd scFlowBox
conda env create -f environment.yml
conda activate scflowbox
python -m pip install -e ".[dev]"
python -m pip check
python data/verify_test_data.py
python -m pytest -q
python examples/run_test_dataset.py
```

The last command performs one JAX training update on 16 synthetic control
cells and 16 synthetic target cells. It then integrates the learned velocity
for four Euler steps. A successful run creates `outputs/quickstart/predicted.npy`
with shape `(16, 8)` and `outputs/quickstart/summary.json` with losses and
population scores. The first execution includes JAX compilation.

For a virtual environment, pinned packages and GPU setup, see
[environments](environments/README.md). Run scripts from the repository root.

## Study data

[H5AD downloads and data guide](data/study/README.md).
The example data below can be inspected without a GPU.

| Data | Download | Contents |
| --- | --- | --- |
| Norman2019 · Figure 2 | [Observed](data/study/norman2019_observed.h5ad) · [Predicted](data/study/norman2019_predictions.h5ad) | 1,244 measured cells and 7,500 predicted states in 50 PCs |
| Norman2019 · Figure 3 | [Guidance](data/study/norman2019_guidance.h5ad) · [Scores](data/study/norman2019_potentials.csv) | 500 controls evaluated under four perturbations, with full-scale corrections |
| SciPlex3 · 24 h | [Counts](data/study/sciplex3_24h.h5ad) · [Group sizes](data/study/sciplex3_groups.csv) | 2,104 cells across three cell lines, nine drugs and matched controls |

After installation, check all files and recompute the 15 pairs of shift and
shape errors in Figure 2.

```bash
python examples/verify_study_data.py
```

## Experiments

The three study workflows start from **processed inputs**. Each guide gives
the required fields, split conventions, command lines and output formats.
The bundled files support example analyses. Full training requires the
original processed matrices and splits. Full benchmark comparisons also
require external model outputs. See [data preparation](data/README.md) before launching training.

| Experiment | Held-out unit | Prediction space | Training and evaluation |
| --- | --- | --- | --- |
| Norman2019 | Single-gene and paired perturbations, five splits | 50 training PCs | [Run variants and summarize](experiments/revision/README_norman.md) |
| SciPlex3 | Drugs across cell lines and doses, splits 6–10 | 100 training PCs | [Train and score held-out drugs](experiments/revision/README_sciplex3.md) |
| Zebrafish | Eight perturbation and stage combinations | 100 aligned features | [Train, average snapshots and evaluate](experiments/zebrafish/README.md) |

Check the two PCA-based input pipelines before training.

```bash
python experiments/revision/norman.py --data-dir data/norman2019 --split 0 --check-data
python experiments/revision/train_sciplex3.py --data-dir data/sciplex3 --split 6 --check-data
```

For a first Norman2019 experiment, run one split with the final model.

```bash
python experiments/revision/norman.py --data-dir data/norman2019 \
    --split 0 --variants V9 --seeds 1 2 --output-dir outputs/norman --save-predictions
python experiments/revision/summarize_norman.py --output-dir outputs/norman --splits 0
```

**Variant naming matters.** V9 is the final model in the revised study.
It uses flow matching, the potential branch, contrastive supervision and
adaptive gating. Both the endpoint loss and the explicit gate penalty are
disabled. Earlier training code called this recipe `Pot_woGateReg` or
`V7/M7`. The revised study uses V7 for a different ablation. The Norman2019
driver supports V1–V6 and V9. See the [variant table](experiments/revision/README_norman.md#ablations)
and [reproduction limits](docs/reproducibility.md).

## Code and outputs

| Path | Purpose |
| --- | --- |
| [scflowbox/gf0415.py](scflowbox/gf0415.py) | Flax model, potential gradient, velocity correction and trainer |
| [experiments/revision](experiments/revision) | Multi-condition updates, genetic and chemical experiments and summaries |
| [experiments/zebrafish](experiments/zebrafish) | Stage-specific training, snapshot checks and population metrics |
| [results/summary_tables](results/summary_tables) | Output interpretation and an example CPU report |
| [tests](tests) | Small regression tests using synthetic inputs |
| [scripts](scripts) and [configs](configs) | Original workflow and legacy early-stopping configuration |

## Citation and license

Cite the associated study and record the software version and commit used for
analysis. See [CITATION.cff](CITATION.cff) for software metadata and the
[changelog](CHANGELOG.md) for workflow changes. The [MIT license](LICENSE)
covers the software. Follow each provider's terms when obtaining study data.
