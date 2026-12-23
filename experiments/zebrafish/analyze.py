"""Average per-cell aligned states and evaluate the eight zebrafish holdouts."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

CONDITIONS = (
    "cdx4_cdx1a_36", "epha4a_control_48", "hgfa_control_72", "mafba_control_18",
    "mafba_control_24", "noto_control_18", "noto_control_24", "noto_control_36",
)
STEPS = tuple(range(1500, 5101, 300))


def checked(x, ids, features):
    """Validate aligned coordinates, independently of the expression matrix."""
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != 100 or not len(x):
        raise ValueError("Expected a nonempty cells by 100 matrix in X_aligned")
    if x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("Expected finite numeric X_aligned coordinates")
    for name, labels, size in (("cell IDs", ids, len(x)), ("features", features, x.shape[1])):
        labels = np.asarray(labels)
        if (labels.shape != (size,) or labels.dtype.kind != "U"
                or len(set(labels)) != size or any(not s.strip() for s in labels)):
            raise ValueError(f"Expected {size} unique, nonempty string {name}")
    return x, np.asarray(ids), np.asarray(features)


def read_snapshot(path, condition, seed, step):
    if path.suffix == ".h5ad":
        import anndata as ad

        a = ad.read_h5ad(path)
        if not len(a.obs) or not (a.obs["condition"].astype(str) == condition).all():
            raise ValueError(f"{path}: wrong condition")
        meta = a.uns["zc_export"]
        if meta["iteration"] != step or meta["train_seed"] != seed:
            raise ValueError(f"{path}: unexpected iteration or training seed")
        # Older exports used generated row numbers as obs_names. Those cannot
        # establish that the same control cells were used at every checkpoint.
        ids = a.obs["source_cell_id"]
        if ids.isna().any():
            raise ValueError(f"{path}: missing source IDs")
        x = a.obsm["X_aligned"]
        features = (x.columns if hasattr(x, "columns") else a.uns["aligned_features"])
        return checked(x, ids.to_numpy(dtype=str), np.asarray(features, dtype=str))
    with np.load(path, allow_pickle=False) as data:
        if (data["condition"].item() != condition or data["train_seed"].item() != seed
                or data["iteration"].item() != step):
            raise ValueError(f"{path}: unexpected condition, iteration or training seed")
        return checked(data["X_aligned"], data["source_cell_id"], data["aligned_features"])


def average(root, condition, seed, h5ad=False):
    """Consume one checkpoint at a time. Fail on reordered rows or features."""
    for step in STEPS:
        if h5ad:
            path = (root / f"iter{step:06d}" / "scflowbox" / condition
                    / f"flowbox_best_pred_{condition}.h5ad")
        else:
            path = root / condition / f"iter{step:06d}.npz"
        x, ids, features = read_snapshot(path, condition, seed, step)
        if step == STEPS[0]:
            source, axes = ids, features
            total = np.zeros_like(x, dtype=np.float64)
        if not np.array_equal(source, ids) or not np.array_equal(axes, features):
            raise ValueError(f"{path}: cell IDs or features differ in content or order")
        total += x
    return checked((total / len(STEPS)).astype(np.float32), source, axes)


def write_average(root, output, condition, seed, h5ad=False):
    x, ids, axes = average(root, condition, seed, h5ad)
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{condition}.npz").open("xb") as stream:
        np.savez_compressed(stream, X_aligned=x, source_cell_id=ids, aligned_features=axes,
                            condition=condition, train_seed=seed, iterations=STEPS)


def mean_distance(x, y, batch=256):
    return sum(cdist(x[i:i + batch], y).sum() for i in range(0, len(x), batch)) / (len(x) * len(y))


def sample(x, limit, seed):
    if limit == 0 or len(x) <= limit:
        return x
    return x[np.sort(np.random.default_rng(seed).choice(len(x), size=limit, replace=False))]


def score(observed, predicted, limit=2000):
    if limit < 0 or observed.shape != predicted.shape or len(observed) == 0:
        raise ValueError("Require equal nonzero population sizes, matched features and a nonnegative limit")
    a = observed.mean(axis=0, dtype=np.float64)
    b = predicted.mean(axis=0, dtype=np.float64)
    x, y = sample(observed, limit, 42), sample(predicted, limit, 43)
    energy = 2 * mean_distance(x, y) - mean_distance(x, x) - mean_distance(y, y)
    return {
        "E_sq": 2 * np.sum((a - b) ** 2),
        "E_l2": energy,
        "endpoint_l2": np.linalg.norm(a - b),
        "aligned_rmse": np.sqrt(np.mean((a - b) ** 2)),
    }


def centroid_accuracy(observed, predicted):
    if len(observed) < 2 or observed.shape != predicted.shape:
        raise ValueError("Need at least two matched condition centroids")
    distances = cdist(predicted, observed)
    return (distances.diagonal()[:, None] < distances).sum() / (len(observed) * (len(observed) - 1))


def evaluate(predictions, truth, seed, limit):
    rows, actual, forecasts = [], [], []
    for condition in CONDITIONS:
        with np.load(predictions / f"{condition}.npz", allow_pickle=False) as f:
            if (f["condition"].item() != condition or f["train_seed"].item() != seed
                    or not np.array_equal(f["iterations"], STEPS)):
                raise ValueError(f"{condition}: wrong condition, training seed or checkpoint schedule")
            y, ids, features = checked(f["X_aligned"], f["source_cell_id"], f["aligned_features"])
        with np.load(truth / f"{condition}.npz", allow_pickle=False) as f:
            if f["condition"].item() != condition:
                raise ValueError(f"{condition}: wrong observed condition")
            x, _, axes = checked(f["X_aligned"], f["cell_id"], f["aligned_features"])
            if not np.array_equal(axes, features):
                raise ValueError(f"{condition}: incompatible aligned features")
            if not np.array_equal(f["source_cell_id"], ids):
                raise ValueError(f"{condition}: unexpected control population")
        if rows and not np.array_equal(common_axes, axes):
            raise ValueError("Centroid comparisons require a shared basis across conditions")
        common_axes = axes
        rows.append(dict(condition=condition, n_cells=len(y), **score(x, y, limit)))
        actual.append(x.mean(0, dtype=np.float64))
        forecasts.append(y.mean(0, dtype=np.float64))
    means = {k: np.mean([row[k] for row in rows]) for k in rows[0] if k not in ("condition", "n_cells")}
    ca = centroid_accuracy(np.stack(actual), np.stack(forecasts))
    return rows + [dict(condition="mean", **means, CA=ca)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="operation", required=True)
    avg = subs.add_parser("average", help="Average 13 predictions per held-out condition")
    avg.add_argument("--root", type=Path, required=True)
    avg.add_argument("--condition", choices=CONDITIONS)
    avg.add_argument("--h5ad", action="store_true", help="Read annotated H5AD snapshots")
    ev = subs.add_parser("evaluate", help="Compare all eight averaged distributions")
    ev.add_argument("--predictions", type=Path, required=True)
    ev.add_argument("--truth", type=Path, required=True)
    ev.add_argument("--limit", type=int, default=2000, help="Cells per distribution for energy, 0 for all")
    for sub in (avg, ev):
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.operation == "average":
        for c in ([args.condition] if args.condition else CONDITIONS):
            write_average(args.root, args.output, c, args.seed, args.h5ad)
    else:
        rows = evaluate(args.predictions, args.truth, args.seed, args.limit)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[*rows[0], "CA", "train_seed", "energy_limit"])
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(row, train_seed=args.seed, energy_limit=args.limit))


if __name__ == "__main__":
    main()
