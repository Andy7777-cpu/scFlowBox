# scFlowBox

scFlowBox is a potential-guided conditional flow matching framework for distribution-aware single-cell perturbation response modeling.

## Overview

scFlowBox models perturbation-induced single-cell population responses by combining conditional flow matching with a learnable potential-guided transition mechanism. The framework is designed to improve distribution-level response modeling and provide transition-oriented diagnostics in single-cell perturbation benchmarks.

## Repository structure

```text
scFlowBox_release/
  scflowbox/              Core model implementation
  scripts/                Training, prediction, and evaluation scripts
  configs/                Example configuration files
  examples/               Minimal examples
  docs/                   Reproducibility notes
  results/summary_tables/ Lightweight summary tables
```

## Installation

```bash
conda create -n scflowbox python=3.11 -y
conda activate scflowbox
pip install -r requirements.txt
```

For GPU-enabled JAX, install the CUDA-compatible JAX build according to the target server CUDA version.

## Main scripts

- `scflowbox/gf0415.py`: core scFlowBox model and trainer implementation.
- `scripts/testmp0415_earlystop.py`: training entry point with early stopping.
- `scripts/export_flowbox_best_and_recompare.py`: checkpoint export and prediction generation.
- `scripts/evaluate_zebrafish_final_predictions.py`: Zebrafish evaluation script.
- `scripts/compute_metrics.py`: final metric computation wrapper.
- `scripts/run_final8_cellflow_compare.py`: CellFlow comparison wrapper.

## Reproducibility

See `docs/reproducibility.md` for command templates.

## Data availability

Large processed datasets, trained checkpoints, and reproducibility packages will be deposited on Zenodo. Raw datasets should be obtained from their original data providers according to their respective licenses.

## Citation

If you use scFlowBox, please cite the associated manuscript and the archived software release.
