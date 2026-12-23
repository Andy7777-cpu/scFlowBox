# Minimal CPU example

After [installation](../README.md#install-and-run), run from the repository root.

```bash
python data/verify_test_data.py
python examples/run_test_dataset.py --seed 7 --out-dir outputs/quickstart
```

The input has one control population and one perturbed population. Each row
contains eight synthetic coordinates. The groups are unpaired. The script
shuffles the target rows before the flow-matching update.

1. Verify the CSV digest and initialize a compact four-layer model.
2. Optimize the flow and contrastive objectives for one update.
3. Integrate four Euler steps from the control population. Check at every
   step that the velocity equals the base plus correction and that the
   multi-layer weights sum to one.
4. Save the final state matrix and calculate population scores against the
   synthetic target.

Compare the JSON structure with the [CPU reference](../results/summary_tables/toy_cpu.json).
Different hardware and library builds can change the last digits. This
in-sample check tests the computation. It cannot establish accuracy on
unseen perturbations. Choose a new `--out-dir` to keep earlier outputs.
