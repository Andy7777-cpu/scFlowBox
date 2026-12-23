"""Extract the small study companion from the public scPerturb v1.4 count matrix."""
import argparse
import hashlib
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

SOURCE = "https://doi.org/10.5281/zenodo.13350497"
DIGEST = "603ed16c5e25401c8a7f5bb0b2b045179701017d65dcfc6aeea71722a66cd10a"
DRUGS = [
    "Alvespimycin (17-DMAG) HCl", "Belinostat (PXD101)", "Dacinostat (LAQ824)",
    "Flavopiridol HCl", "Givinostat (ITF2357)", "Hesperadin",
    "Quisinostat (JNJ-26481585) 2HCl", "TAK-901", "Tanespimycin (17-AAG)",
]
SEED = 42


def column(table, key):
    x = table[key]
    if isinstance(x, h5py.Group):
        return pd.Categorical.from_codes(x["codes"][:], x["categories"].asstr()[:])
    return x[:]


def subset(h):
    axes = ["cell_line", "perturbation", "dose_value", "replicate"]
    meta = pd.DataFrame({k: column(h["obs"], k) for k in axes + ["time", "dose_unit"]})
    valid = (meta.time == 24) & (meta.dose_unit == "nM") & meta.perturbation.isin(DRUGS + ["control"])
    groups = meta.loc[valid].dropna().groupby(axes, observed=True, sort=False).groups
    rng = np.random.default_rng(SEED)
    rows = []
    for key in sorted(groups):
        group = np.asarray(groups[key], dtype=np.int64)
        limit = 64 if key[1] == "control" else 8
        rows.extend(rng.choice(group, min(len(group), limit), replace=False))
    rows = np.sort(rows)
    if len(groups) != 222 or len(rows) != 2104 or len(np.unique(rows)) != len(rows):
        raise ValueError("Unexpected group membership or duplicate cell selection")

    obs = meta.loc[rows].copy()
    for k in ["cell_line", "perturbation", "dose_unit", "replicate"]:
        obs[k] = obs[k].cat.remove_unused_categories()
    obs["source_row"] = rows
    obs["control"] = obs.perturbation == "control"
    obs.index = pd.Index([f"sciplex3_{i}" for i in rows], dtype=object)
    # Read only selected rows of the original CSR matrix. No dense cell-by-gene copy.
    x = h["X"]
    offsets = x["indptr"][:]
    p = np.r_[0, np.cumsum(offsets[rows + 1] - offsets[rows], dtype=np.int64)]
    counts = np.empty(p[-1], dtype=np.int32)
    columns = np.empty(p[-1], dtype=np.int32)
    values = x["data"]
    indices = x["indices"]
    for j, i in enumerate(rows):
        src = slice(offsets[i], offsets[i + 1])
        dst = slice(p[j], p[j + 1])
        raw = values[src]
        if np.any(raw < 0) or np.any(raw > np.iinfo(np.int32).max):
            raise ValueError("Expected nonnegative counts in int32 range")
        counts[dst] = raw
        columns[dst] = indices[src]
    matrix = sparse.csr_matrix((counts, columns, p), shape=(len(rows), x.attrs["shape"][1]))
    matrix.eliminate_zeros()
    keep = np.unique(matrix.indices)
    symbols = h["var"]["gene_symbol"].asstr()[:][keep]
    ensembl = column(h["var"], "ensembl_id")[keep].remove_unused_categories()
    var = pd.DataFrame({"source_column": keep, "ensembl_id": pd.Categorical(ensembl)},
                       index=pd.Index(symbols, dtype=object))
    result = ad.AnnData(matrix[:, keep].tocsr(), obs=obs, var=var)
    result.uns["source_doi"] = SOURCE
    result.uns["source_sha256"] = DIGEST
    result.uns["license"] = "https://creativecommons.org/licenses/by/4.0/"
    result.uns["attribution"] = "Peidli et al., scPerturb v1.4. Original study by Srivatsan et al."
    result.uns["selection"] = "24 h. Up to 8 per treated stratum, 64 per control stratum. All-zero columns removed."
    result.uns["sampling_seed"] = SEED
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="SrivatsanTrapnell2020_sciplex3.h5ad from scPerturb v1.4")
    parser.add_argument("output", type=Path, help="A new H5AD output path")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing file")
    with args.input.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("Input differs from the scPerturb v1.4 source file")
    with h5py.File(args.input, "r") as h:
        data = subset(h)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    data.write_h5ad(args.output, compression="gzip")
    print(f"Wrote {data.n_obs:,} cells and {data.n_vars:,} features to {args.output}")


if __name__ == "__main__":
    main()
