#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors


CONDITIONS = [
    "cdx4_cdx1a_36",
    "epha4a_control_48",
    "hgfa_control_72",
    "mafba_control_18",
    "mafba_control_24",
    "noto_control_18",
    "noto_control_24",
    "noto_control_36",
]


def to_dense_array(x):
    if sparse.issparse(x):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32)


def get_rep(adata_obj):
    if "X_aligned" in adata_obj.obsm:
        return to_dense_array(adata_obj.obsm["X_aligned"])
    return to_dense_array(adata_obj.X)


def energy_distance_nd(x, y, max_n=2000, seed=42):
    x = to_dense_array(x)
    y = to_dense_array(y)

    rng_x = np.random.default_rng(seed)
    rng_y = np.random.default_rng(seed + 1)

    if x.shape[0] > max_n:
        idx = np.sort(rng_x.choice(x.shape[0], size=max_n, replace=False))
        x = x[idx]
    if y.shape[0] > max_n:
        idx = np.sort(rng_y.choice(y.shape[0], size=max_n, replace=False))
        y = y[idx]

    dxy = cdist(x, y, metric="euclidean").mean()
    dxx = cdist(x, x, metric="euclidean").mean()
    dyy = cdist(y, y, metric="euclidean").mean()
    return float(2.0 * dxy - dxx - dyy)


def rmse_mean(x, y):
    x = to_dense_array(x)
    y = to_dense_array(y)
    return float(np.sqrt(np.mean((x.mean(axis=0) - y.mean(axis=0)) ** 2)))


def fraction_overlap(true_labels, pred_labels):
    a = pd.Series(true_labels).astype(str).value_counts(normalize=True)
    b = pd.Series(pred_labels).astype(str).value_counts(normalize=True)
    idx = sorted(set(a.index).union(set(b.index)))
    return float(np.minimum(a.reindex(idx, fill_value=0), b.reindex(idx, fill_value=0)).sum())


def make_label_transfer_reference(adata_obj, exclude_condition, max_per_condition=1000, seed=123):
    obs = adata_obj.obs
    if "condition" not in obs.columns:
        raise ValueError("adata.obs must contain 'condition'")
    if "cell_type_broad" not in obs.columns:
        raise ValueError("adata.obs must contain 'cell_type_broad'")

    conds = obs["condition"].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    selected = []

    for cond in sorted(pd.unique(conds)):
        if cond == exclude_condition:
            continue
        idx = np.where(conds == cond)[0]
        if len(idx) == 0:
            continue
        take = min(max_per_condition, len(idx))
        selected.append(rng.choice(idx, size=take, replace=False))

    selected = np.sort(np.concatenate(selected))
    ref = adata_obj[selected].copy()

    x_ref = get_rep(ref)
    y_ref = ref.obs["cell_type_broad"].astype(str).to_numpy()

    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(x_ref)
    return nn, y_ref


def transfer_labels(x_pred, nn, y_ref):
    _, idx = nn.kneighbors(to_dense_array(x_pred), n_neighbors=1)
    return y_ref[idx[:, 0]]


def find_scflowbox_pred(cond, roots):
    for root in roots:
        p = Path(root) / cond / f"flowbox_best_pred_{cond}.h5ad"
        if p.exists():
            return p
    return None


def evaluate_one_model(model_name, pred_path, true_x, true_labels, nn, y_ref, max_edist_n):
    pred = ad.read_h5ad(pred_path)
    pred_x = get_rep(pred)

    pred_labels = None
    if "cell_type_broad_transfer" in pred.obs.columns:
        pred_labels = pred.obs["cell_type_broad_transfer"].astype(str).to_numpy()
    elif "cell_type_broad" in pred.obs.columns:
        pred_labels = pred.obs["cell_type_broad"].astype(str).to_numpy()
    else:
        pred_labels = transfer_labels(pred_x, nn, y_ref)

    return {
        "model": model_name,
        "n_pred_cells": int(pred_x.shape[0]),
        "e_distance_X_aligned": energy_distance_nd(true_x, pred_x, max_n=max_edist_n),
        "rmse_mean_X_aligned": rmse_mean(true_x, pred_x),
        "fraction_overlap": fraction_overlap(true_labels, pred_labels),
        "prediction_path": str(pred_path),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default="data/zebrafish_flowbox_eval_Xaligned100_final8.h5ad")
    ap.add_argument("--cellflow_root", required=True)
    ap.add_argument("--scflowbox_roots", nargs="+", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--out_tex", default=None)
    ap.add_argument("--max_edist_n", type=int, default=2000)
    args = ap.parse_args()

    data_path = Path(args.data_path)
    print(f"Loading true/reference data: {data_path}")
    adata = ad.read_h5ad(data_path)

    all_rows = []
    compare_rows = []

    for cond in CONDITIONS:
        print(f"\n===== {cond} =====")

        mask = adata.obs["condition"].astype(str).to_numpy() == cond
        if mask.sum() == 0:
            print(f"[WARN] no true cells for {cond}; skip")
            continue

        true = adata[mask].copy()
        true_x = get_rep(true)
        true_labels = true.obs["cell_type_broad"].astype(str).to_numpy()

        nn, y_ref = make_label_transfer_reference(adata, exclude_condition=cond)

        cf_path = Path(args.cellflow_root) / cond / f"cellflow_pred_{cond}.h5ad"
        sc_path = find_scflowbox_pred(cond, args.scflowbox_roots)

        if not cf_path.exists():
            print(f"[WARN] missing CellFlow prediction: {cf_path}")
            continue
        if sc_path is None:
            print(f"[WARN] missing scFlowBox prediction for {cond}")
            continue

        cf = evaluate_one_model("CellFlow", cf_path, true_x, true_labels, nn, y_ref, args.max_edist_n)
        sc = evaluate_one_model("scFlowBox", sc_path, true_x, true_labels, nn, y_ref, args.max_edist_n)

        for row in [cf, sc]:
            row["condition"] = cond
            row["n_true_cells"] = int(true_x.shape[0])
            all_rows.append(row)

        delta_e = sc["e_distance_X_aligned"] - cf["e_distance_X_aligned"]
        rel = delta_e / cf["e_distance_X_aligned"]
        winner = "scFlowBox" if sc["e_distance_X_aligned"] < cf["e_distance_X_aligned"] else "CellFlow"

        compare_rows.append({
            "condition": cond,
            "n_true_cells": int(true_x.shape[0]),
            "CellFlow_pred_cells": cf["n_pred_cells"],
            "scFlowBox_pred_cells": sc["n_pred_cells"],
            "CellFlow_E_distance": cf["e_distance_X_aligned"],
            "scFlowBox_E_distance": sc["e_distance_X_aligned"],
            "Delta_E_scFlowBox_minus_CellFlow": delta_e,
            "Relative_change": rel,
            "Winner": winner,
            "CellFlow_RMSE_mean": cf["rmse_mean_X_aligned"],
            "scFlowBox_RMSE_mean": sc["rmse_mean_X_aligned"],
            "CellFlow_fraction_overlap": cf["fraction_overlap"],
            "scFlowBox_fraction_overlap": sc["fraction_overlap"],
            "CellFlow_prediction_path": cf["prediction_path"],
            "scFlowBox_prediction_path": sc["prediction_path"],
        })

        print(f"CellFlow  E={cf['e_distance_X_aligned']:.6f}, RMSE={cf['rmse_mean_X_aligned']:.6f}, overlap={cf['fraction_overlap']:.6f}")
        print(f"scFlowBox E={sc['e_distance_X_aligned']:.6f}, RMSE={sc['rmse_mean_X_aligned']:.6f}, overlap={sc['fraction_overlap']:.6f}")
        print(f"Winner: {winner}")

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    compare = pd.DataFrame(compare_rows)
    compare.to_csv(out_csv, index=False)

    detail_csv = out_csv.with_name(out_csv.stem + "_long.csv")
    pd.DataFrame(all_rows).to_csv(detail_csv, index=False)

    print(f"\nSaved comparison CSV: {out_csv}")
    print(f"Saved long metrics CSV: {detail_csv}")

    if args.out_tex:
        tex = compare.copy()
        numeric_cols = [
            "CellFlow_E_distance",
            "scFlowBox_E_distance",
            "Delta_E_scFlowBox_minus_CellFlow",
            "Relative_change",
            "CellFlow_RMSE_mean",
            "scFlowBox_RMSE_mean",
            "CellFlow_fraction_overlap",
            "scFlowBox_fraction_overlap",
        ]
        for c in numeric_cols:
            if c in tex.columns:
                if c == "Relative_change":
                    tex[c] = tex[c].map(lambda x: f"{x*100:+.2f}%")
                else:
                    tex[c] = tex[c].map(lambda x: f"{x:.4f}")
        tex_path = Path(args.out_tex)
        tex.to_latex(tex_path, index=False, escape=True)
        print(f"Saved LaTeX table: {tex_path}")

    print("\nWin count:")
    print(compare["Winner"].value_counts())

    print("\nMean E-distance:")
    print("CellFlow:", compare["CellFlow_E_distance"].mean())
    print("scFlowBox:", compare["scFlowBox_E_distance"].mean())

    print("\nMean RMSE:")
    print("CellFlow:", compare["CellFlow_RMSE_mean"].mean())
    print("scFlowBox:", compare["scFlowBox_RMSE_mean"].mean())

    print("\nMean fraction overlap:")
    print("CellFlow:", compare["CellFlow_fraction_overlap"].mean())
    print("scFlowBox:", compare["scFlowBox_fraction_overlap"].mean())


if __name__ == "__main__":
    main()
