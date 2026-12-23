"""Aggregate complete paired-seed SciPlex3 runs at full floating-point precision."""
import argparse
from pathlib import Path

import pandas as pd


COLUMNS = {
    "conv": ["encoded_e_dist_sq", "encoded_e_dist_l2", "encoded_mmd", "decoded_r2",
             "decoded_e_dist_l2", "deg50_e_dist_l2", "r_ctrl_all", "sys_r_all",
             "sys_r_deg50", "pca_std_mae", "pca_std_r", "pca_cov_frob"],
    "official": ["corr_all", "corr_all_allpert", "corr_20de_allpert", "rmse_all",
                 "rmse_20de", "jaccard"],
    "ca": ["ca_gene", "ca_pca"],
}
COUNTS = {6: 535, 7: 534, 8: 525, 9: 531, 10: 83}


def read_split(folder, split, seeds):
    """Average paired seeds within a condition or cell line before pooling."""
    blocks = {}
    for source, metrics in COLUMNS.items():
        key = "cell_line" if source == "ca" else "condition"
        runs = []
        for seed in seeds:
            path = folder / f"{source}_s{seed}_sched4000_split{split}_step4000.csv"
            frame = pd.read_csv(path)
            if source == "ca":
                frame = frame.loc[frame.task == "ALL"]
            if not ((frame.split == split) & (frame.seed == seed)).all():
                raise ValueError(f"Incorrect split or seed in {path}")
            run = frame.set_index(key, verify_integrity=True)[metrics].sort_index()
            expected = 3 if source == "ca" else COUNTS[split]
            if len(run) != expected or (runs and not runs[0].index.equals(run.index)):
                raise ValueError(f"Expected {expected} matched {key} rows in {path}")
            runs.append(run)
        blocks[source] = pd.concat(runs).groupby(level=0).mean()
    if not blocks["conv"].index.equals(blocks["official"].index):
        raise ValueError(f"Unmatched condition profiles in split {split}.")
    return blocks["conv"].join(blocks["official"]), blocks["ca"].mean()


def summarize(folder):
    rows = []
    results = {k: read_split(folder, k, [1, 2]) for k in COUNTS}
    for setting, splits in (("6-9", range(6, 10)), ("10", [10]), ("6-10", range(6, 11))):
        profiles = pd.concat([results[k][0] for k in splits])
        ca = pd.DataFrame([results[k][1] for k in splits]).mean()
        rows.append(dict(splits=setting, n_records=len(profiles), **profiles.mean(), **ca))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    directory = parser.parse_args().output_dir
    summary = summarize(directory)
    summary.to_csv(directory / "sciplex3_summary.csv", index=False)
    print(summary.to_string(index=False))
