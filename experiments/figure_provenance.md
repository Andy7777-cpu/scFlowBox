# Figure and table guide

This index links the revised study to the code that produces model outputs
or defines a calculation. See the [illustrations](../docs/figures) and [study data](../data/study/README.md)
for the available plots and numeric exports. Complete publication tables and
full benchmark runs require additional inputs.

| Study item | Starting point | Coverage and requirements |
| --- | --- | --- |
| Figure 1 and Figure S1 | [FlowBoxModel](../scflowbox/gf0415.py) and [example](../examples/run_test_dataset.py) | Model architecture, velocity decomposition and layer weights. The example checks both identities during prediction. |
| Figure 2 and Figure S2 | [Norman2019](revision/README_norman.md) with `--save-predictions` | [Figure 2 data](../data/study/README.md#figure-2) include observed and predicted PCA coordinates and errors. Figure S2 requires separate inputs. |
| Figure 3 and Figures S3–S4 | [Model](../scflowbox/gf0415.py) with `return_components=True` and `potential_from_input` | [Figure 3 data](../data/study/README.md#figure-3) include base and guided velocities, corrections and potential scores. Display grids and density masks are separate. |
| Figure 4 and Figures S5–S7 | [Norman2019](revision/README_norman.md), [SciPlex3](revision/README_sciplex3.md), [Zebrafish](zebrafish/README.md) | Use matched splits and metric definitions. Comparison models and full visualization code are required to recreate all panels. |
| Tables 1, 3 and 4 and Tables S4–S6 | [Outputs](../results/summary_tables/README.md) | Condition metrics, centroid comparisons and summaries for scFlowBox. Third-party baselines and some aligned-space metrics require separate outputs. |
| Table 2 and Tables S1–S3 | [Norman2019 variants](revision/README_norman.md#ablations), [protocols](../docs/reproducibility.md) | V1–V6 and V9 recipes and optional timing. V7 and V8 source recipes are unavailable. Use each dataset guide for Table S1. |
| Tables S7–S9 | [Model](../scflowbox/gf0415.py) and [training](revision/norman_training.py) | Final-model guidance and variance settings. Full sweep scripts and per-run results are unavailable. |
| Tables S10–S11 | [Reproduction guide](../docs/reproducibility.md#model-variants) | Additional sensitivity analyses use a reference configuration with a gate penalty. The reference sweep is outside the V9 workflow. |
