"""Aggregate matching per-seed Norman2019 runs, weighting each split-condition once."""

import argparse
import json
from pathlib import Path

import pandas as pd

from norman import RECIPES


def summarize(root, variant, splits, seeds, steps):
    tables, ca_rows = [], []
    for split in splits:
        reference = None
        for seed in seeds:
            run = root / f"split{split}_{variant}_seed{seed}"
            stamp = json.loads((run / "timing.json").read_text(encoding="utf-8"))
            if (stamp["variant"], stamp["split"], stamp["seed"], stamp["total_steps"]) != (
                RECIPES[variant], split, seed, steps
            ):
                raise ValueError(f"Unexpected configuration in {run}")
            metrics = pd.read_csv(run / "metrics.csv").rename(columns={"combination": "condition"})
            systema = pd.read_csv(run / "systema.csv")
            ca = pd.read_csv(run / "ca.csv")
            keys = ["condition", "split", "task", "seed", "variant", "n_true"]
            merged = metrics.merge(systema, on=keys, validate="one_to_one")
            if len(merged) != len(metrics) or len(merged) != len(systema) or merged.empty:
                raise ValueError(f"Mismatched condition rows in {run}")
            conditions = set(zip(merged["condition"], merged["task"]))
            if reference is not None and reference != conditions:
                raise ValueError(f"Different held-out conditions across seeds in split {split}")
            reference = conditions
            tables.append(merged)
            ca_rows.append(ca)
    metrics = pd.concat(tables, ignore_index=True)
    ca = pd.concat(ca_rows, ignore_index=True)
    columns = [
        "encoded_e_dist_sq", "encoded_e_dist_l2", "encoded_mmd", "encoded_std_mae", "encoded_std_r",
        "decoded_r2", "deg50_e_dist_l2", "sys_r_deg50", "corr_all_allpert", "corr_20de_allpert",
        "rmse_all", "rmse_20de",
    ]
    by_condition = metrics.groupby(["split", "condition", "task"])[columns].mean().reset_index()
    rows = []
    for group in ["ALL", *sorted(by_condition["task"].unique())]:
        group_data = by_condition if group == "ALL" else by_condition[by_condition["task"] == group]
        ca_by_split = ca[ca["task"] == group].groupby("split")["ca_gene"].mean()
        rows.append(dict(
            variant=variant, task=group, splits=group_data["split"].nunique(), seeds=len(seeds),
            conditions=len(group_data), ca_splits=len(ca_by_split), ca_gene=ca_by_split.mean(),
            **group_data[columns].mean().to_dict(),
        ))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Parent of completed run folders")
    parser.add_argument("--variants", nargs="+", choices=RECIPES, default=["V9"])
    parser.add_argument("--splits", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--steps", type=int, default=4000)
    args = parser.parse_args()
    if any(len(values) != len(set(values)) for values in (args.splits, args.seeds, args.variants)):
        parser.error("Duplicate splits, seeds or variants")
    result = []
    for variant in args.variants:
        result.extend(summarize(args.output_dir, variant, args.splits, args.seeds, args.steps))
    print(pd.DataFrame(result).to_csv(index=False), end="")
