# Reproducibility notes

This repository contains the core implementation and command templates for scFlowBox.

## Main workflow

1. Prepare processed AnnData files.
2. Train scFlowBox using `scripts/testmp0415_earlystop.py`.
3. Export predictions from the best checkpoint using `scripts/export_flowbox_best_and_recompare.py`.
4. Evaluate predictions using the unified evaluator scripts.

Large datasets and trained checkpoints are not stored in this GitHub repository.
