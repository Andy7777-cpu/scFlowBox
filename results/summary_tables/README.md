# Reading the outputs

[toy_cpu.json](toy_cpu.json) is a run of the synthetic example with seed 7.
It contains an input digest, backend, schedule, loss components and four
population scores. It is useful for checking a new installation. It contains
no study measurements.

For population matrices X and Y with mean difference d, the example reports
`e_sq` as twice the squared Euclidean norm of d and `rmse_mean` as the root
mean square of d. `energy_l2` is twice the mean cross-population distance
minus the two within-population means. `mmd_squared` uses a Gaussian kernel
whose squared bandwidth is the median positive squared distance in the pooled
sample. Both within-population means include self-pairs. The example uses
all cells. Study scripts can subsample and operate in different feature spaces.

| Workflow | Produced files | Aggregation |
| --- | --- | --- |
| [Norman2019](../../experiments/revision/README_norman.md) | `metrics.csv`, `systema.csv`, `ca.csv`, `timing.json` per run | `summarize_norman.py` prints CSV to standard output. Retain `task` and `variant`. |
| [SciPlex3](../../experiments/revision/README_sciplex3.md) | `conv_*.csv`, `official_*.csv`, `ca_*.csv` per run | `summarize_sciplex3.py` writes `sciplex3_summary.csv` after checking both seeds and split sizes. |
| [Zebrafish](../../experiments/zebrafish/README.md) | Snapshots, truth files and averaged predictions | `analyze evaluate` writes one row per condition and an aggregate row. Keep training seeds separate. |

Use unrounded, matched per-condition scores for method comparisons. Specify
the baseline, metric direction and denominator for each reported percentage.
For a decrease in an error use `100 * (baseline - model) / baseline` with
a positive baseline. Keep changes in accuracy on a 0–1 scale distinct from
relative changes. A difference of 0.01 corresponds to one percentage point.
