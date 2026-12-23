"""Verify the study downloads and recompute selected Norman2019 results on CPU."""
import hashlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial.distance import cdist

DATA = Path(__file__).resolve().parents[1] / "data" / "study"


def check_files():
    entries = (DATA / "SHA256SUMS").read_text("ascii").splitlines()
    if len(entries) != 7:
        raise ValueError("Expected four H5ADs and three CSVs")
    for line in entries:
        digest, name = line.split()
        raw = (DATA / name).read_bytes()
        if name.endswith(".csv"):
            raw = raw.replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected checksum for {name}")


def read(name, shape):
    a = ad.read_h5ad(DATA / (name + ".h5ad"))
    if a.shape != shape or not a.obs_names.is_unique or not a.var_names.is_unique:
        raise ValueError(f"Unexpected dimensions or duplicate axis labels in {name}")
    values = a.X.data if sparse.issparse(a.X) else a.X
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite values in {name}")
    return a


def shift_shape(observed, predicted):
    """Compute distances between means and between separately centered samples."""
    x, y = observed.astype(np.float64), predicted.astype(np.float64)
    shift = np.linalg.norm(x.mean(0) - y.mean(0))
    x -= x.mean(0)
    y -= y.mean(0)
    shape = 2 * cdist(x, y).mean() - cdist(x, x).mean() - cdist(y, y).mean()
    return shift, shape


def norman():
    obs = read("norman2019_observed", (1244, 50))
    pred = read("norman2019_predictions", (7500, 50))
    scores = pd.read_csv(DATA / "norman2019_errors.csv")
    if len(scores) != 15 or scores.duplicated(["condition", "method"]).any():
        raise ValueError("Expected 15 unique condition and method combinations")
    np.testing.assert_array_equal(obs.var_names, pred.var_names)
    for row in scores.itertuples():
        x = obs.X[obs.obs.condition == row.condition]
        y = pred.X[(pred.obs.condition == row.condition) & (pred.obs.method == row.method)]
        np.testing.assert_equal((len(x), len(y)), (row.n_observed, row.n_predicted))
        np.testing.assert_allclose(shift_shape(x, y), (row.shift, row.shape), atol=1e-6, rtol=1e-6)
    print("Figure 2: all 15 pairs of shift and shape errors match.")
    fields = read("norman2019_guidance", (2000, 50))
    np.testing.assert_array_equal(obs.var_names, fields.var_names)
    layers = fields.layers
    np.testing.assert_allclose(layers["velocity_base"] + layers["velocity_correction"],
                               layers["velocity_guided"], atol=1e-6, rtol=1e-6)
    phi = pd.read_csv(DATA / "norman2019_potentials.csv")
    for target, group in fields.obs.groupby("target_condition", observed=True):
        cells = fields[group.index]
        ids = group.control_id.to_numpy()
        np.testing.assert_equal((len(set(ids)), int(group.displayed.sum())), (500, 8))
        np.testing.assert_array_equal(obs[ids].X, cells.X)
        subset = phi[phi.target_condition == target]
        controls = subset[subset.population == "control"].set_index("row_id").loc[ids]
        np.testing.assert_allclose(controls[["PC1", "PC2"]], cells.X[:, :2], atol=1e-6)
        np.testing.assert_allclose(controls.potential_score, group.potential_score, atol=1e-6)
        perturbed = subset[subset.population == "observed_perturbed"]
        print(f"{target}: median potential {controls.potential_score.median():.3f} "
              f"(control), {perturbed.potential_score.median():.3f} (perturbed)")
    print("Figure 3: checked 2,000 velocity decompositions and 32 displayed vectors.")


def sciplex3():
    data = read("sciplex3_24h", (2104, 27303))
    if not sparse.issparse(data.X) or data.X.dtype.kind not in "iu" or data.X.data.min() < 0:
        raise ValueError("Expected a sparse matrix of nonnegative counts")
    keys = ["cell_line", "perturbation", "dose_value", "replicate"]
    obs = data.obs
    groups = obs.groupby(keys, observed=True).size().rename("n_cells").reset_index()
    reference = pd.read_csv(DATA / "sciplex3_groups.csv")
    merged = reference.merge(groups, how="outer", on=keys, validate="one_to_one")
    np.testing.assert_equal(len(merged), 222)
    np.testing.assert_array_equal(merged.n_cells_x, merged.n_cells_y)
    np.testing.assert_equal(int(obs.control.sum()), 384)
    np.testing.assert_equal(obs.source_row.nunique(), data.n_obs)
    np.testing.assert_equal(obs.time.unique().tolist(), [24.0])
    print("SciPlex3: verified 2,104 cells across 222 strata including matched controls.")


if __name__ == "__main__":
    check_files()
    norman()
    sciplex3()
