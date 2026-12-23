# Reproduction guide

## Choose a workflow

For an installation check, run the [synthetic example](../examples/README.md).
For a study run, first assemble the [processed inputs](../data/README.md).
Each dataset has its own entry point because the unit held out, condition
features and prediction rules differ.

| Workflow | Seeds | Updates | Prediction |
| --- | --- | --- | --- |
| [Norman2019](../experiments/revision/README_norman.md) | 1, 2 | 4,000 | 80 Euler steps from reserved controls |
| [SciPlex3](../experiments/revision/README_sciplex3.md) | 1, 2 | 4,000 | 80 Euler steps from cell-line-matched controls |
| [Zebrafish](../experiments/zebrafish/README.md) | 42 and separate repeat 2 | 5,100 | 100 Euler steps per snapshot, average 13 predictions per source cell |

Record the commit, environment, hardware, commands, random seeds, input
checksums, split membership and ordered source cell IDs. Use distinct output
directories for new experiments. Repeated evaluations on one split use the
same test conditions. Report the number of splits separately from the
number of optimizer seeds.

## Model variants

The [Norman2019 recipe table](../experiments/revision/README_norman.md#ablations)
uses the revised numbering. The earlier `V7/M7` designation referred to
`Pot_woGateReg`, now **V9**. V9 retains adaptive gating and contrastive
supervision. Its training objective omits the gate penalty and endpoint
alignment. Numerical integration is still needed for prediction.

Revised V7 keeps the potential branch and drops contrastive supervision.
Revised V8 fixes the gate bias and two guidance limits together. Their
original training configurations are unavailable. V1 disables the potential
branch entirely, so it cannot substitute for V7. Supplementary Section S6.2
uses a separate reference model with a gate penalty. Its sensitivity results
should be interpreted against that reference.

In the multi-condition update, the disabled gate-penalty branch supplies
zero gate statistics to the cap update. This preserves the archived behavior
and can change the cap over training. In the Zebrafish implementation the
penalty is zero while gate statistics remain available. The previous
[sample configuration](../configs/zebrafish_example.yaml) describes an
early-stopping workflow with different loss weights.

## Evaluation and timing

- Average repeated seeds within each split and condition before pooling
  conditions. SciPlex3 split 10 repeats 83 conditions. Report it separately
  when estimating performance on unique conditions.
- Centroid accuracy compares the correct condition distance with each
  competing distance. Ties fail the strict comparison. Aggregate with the
  split and cell-line weights specified in each experiment guide.
- For Zebrafish, average predictions only after matching source cell identities,
  feature order, iteration, seed and condition. The snapshot rule was chosen
  after inspecting seed 42 test results. Seed 2 reuses the eight holdouts.
- To time Norman2019 training, add `--bench-steps 200` to its command.
  Report first-update latency including compilation, subsequent wall time
  and synchronized fixed-batch update time separately. Use the same hardware,
  shapes and software for a ratio. A first update includes work beyond
  compilation. Short CPU runs cannot verify the reported H100 timings.

## Verification scope

Small synthetic inputs exercise the shipped model, training steps, prediction
and output handling. The full benchmark has not been rerun for this software
version. The Norman2019 driver reconstructs split evaluation from the
available routines. SciPlex3 depends on the exact gene panel and fingerprints.
Zebrafish has unresolved alignment and source-sampling provenance. See the
[coverage guide](../experiments/figure_provenance.md) for missing inputs,
baselines and analysis stages.
