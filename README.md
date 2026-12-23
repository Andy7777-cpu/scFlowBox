# scFlowBox

**Potential-guided conditional flow matching for single-cell perturbation response modeling**

scFlowBox predicts how a perturbation changes the distribution of cell states.
Starting from control cells, the model combines a conditional velocity with a
learned correction derived from a scalar potential. An adaptive gate controls
the contribution of this correction. The model predicts a population of cell
states. Individual paths are model trajectories, without observed cell-to-cell
matches.

**Software 1.1.0** · [Quick example](examples/README.md) · [Data](data/README.md) ·
[Reproducibility](docs/reproducibility.md) · [Figure and table guide](experiments/figure_provenance.md)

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

## Experiments

The three study workflows start from **processed inputs**. Each guide gives
the required fields, split conventions, command lines and output formats.
The repository includes the synthetic example. Large expression matrices,
original split files, trained weights and third-party predictions are separate
inputs. See [data preparation](data/README.md) before launching training.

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
