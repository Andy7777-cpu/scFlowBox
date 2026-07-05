from pathlib import Path
import os
import functools
import json
import warnings

import numpy as np
import pandas as pd
import anndata as ad
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors

import cellflow
from cellflow.model import CellFlow
from cellflow.utils import match_linear


warnings.filterwarnings("ignore")


REPO_ROOT = Path(os.environ.get("CELLFLOW_REPO_ROOT", ".")).resolve()
DATA_PATH = Path(os.environ.get("ZEBRAFISH_EVAL_DATA_PATH", "data/zebrafish_flowbox_eval_Xaligned100_final8.h5ad"))

FLOWBOX_BASELINE_CSV = REPO_ROOT / "outputs_final_multiheldout/final8_flowbox_baseline_compare.csv"
FLOWBOX_SUMMARY_CSV = REPO_ROOT / "outputs_final_multiheldout/flowbox_final8_export_summary.csv"

OUT_ROOT = Path(os.environ.get("CELLFLOW_OUT_ROOT", str(REPO_ROOT / "outputs_final_multiheldout/cellflow_final8")))
OUT_ROOT.mkdir(parents=True, exist_ok=True)

OUT_CELLFLOW_CSV = OUT_ROOT / "cellflow_final8_compare.csv"
OUT_FINAL_CSV = Path(os.environ.get("CELLFLOW_OUT_FINAL_CSV", str(OUT_ROOT.parent / "final8_all_models_compare.csv")))
OUT_FINAL_MEAN_CSV = Path(os.environ.get("CELLFLOW_OUT_FINAL_MEAN_CSV", str(OUT_ROOT.parent / "final8_all_models_mean_by_model.csv")))

SEED = 123
MAX_PRED_CELLS = int(os.environ.get("CELLFLOW_N_PRED_CELLS", "5000"))
MAX_EDIST_N = 2000
MAX_TRAIN_PER_CONDITION = 1000

# 先用 800 轮做正式补齐版；如果你想更快 smoke test，可以改成 200。
NUM_ITERATIONS = int(os.environ.get("CELLFLOW_NUM_ITERATIONS", "800"))
BATCH_SIZE = 1024


def infer_control_condition(target_condition: str) -> str:
    tp = str(target_condition).split("_")[-1]
    return f"control_control_{tp}"


def get_rep(adata_obj):
    if "X_aligned" in adata_obj.obsm:
        return np.asarray(adata_obj.obsm["X_aligned"], dtype=np.float32)
    return np.asarray(adata_obj.X, dtype=np.float32)


def subsample_indices_by_condition(adata_obj, max_per_condition=1000, seed=123):
    rng = np.random.default_rng(seed)
    conds = adata_obj.obs["condition"].astype(str).to_numpy()
    keep = []

    for cond in sorted(pd.unique(conds)):
        idx = np.where(conds == cond)[0]
        if len(idx) <= max_per_condition:
            keep.append(idx)
        else:
            keep.append(rng.choice(idx, size=max_per_condition, replace=False))

    keep = np.concatenate(keep)
    keep = np.sort(keep)
    return keep


def subsample_adata(adata_obj, n, seed=123):
    if adata_obj.n_obs <= n:
        return adata_obj.copy()
    rng = np.random.default_rng(seed)
    idx = rng.choice(adata_obj.n_obs, size=n, replace=False)
    idx = np.sort(idx)
    return adata_obj[idx].copy()


def subsample_rows(X, n, seed=123):
    X = np.asarray(X, dtype=np.float32)
    if X.shape[0] <= n:
        return X
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=n, replace=False)
    return X[np.sort(idx)]


def energy_distance_nd(x, y, max_n=2000, seed=42):
    x = subsample_rows(x, max_n, seed)
    y = subsample_rows(y, max_n, seed + 1)

    dxy = cdist(x, y, metric="euclidean").mean()
    dxx = cdist(x, x, metric="euclidean").mean()
    dyy = cdist(y, y, metric="euclidean").mean()

    return float(2.0 * dxy - dxx - dyy)


def rmse_mean(x, y):
    mx = np.asarray(x).mean(axis=0)
    my = np.asarray(y).mean(axis=0)
    return float(np.sqrt(np.mean((mx - my) ** 2)))


def fraction_overlap(true_labels, pred_labels):
    a = pd.Series(true_labels).value_counts(normalize=True)
    b = pd.Series(pred_labels).value_counts(normalize=True)
    idx = sorted(set(a.index).union(set(b.index)))
    return float(np.minimum(a.reindex(idx, fill_value=0), b.reindex(idx, fill_value=0)).sum())


def make_reference_for_label_transfer(adata, exclude_condition=None):
    obs = adata.obs
    conds = obs["condition"].astype(str).to_numpy()
    rng = np.random.default_rng(SEED)

    selected = []
    for cond in sorted(pd.unique(conds)):
        if exclude_condition is not None and cond == exclude_condition:
            continue
        idx = np.where(conds == cond)[0]
        if len(idx) == 0:
            continue
        take = min(1000, len(idx))
        selected.append(rng.choice(idx, size=take, replace=False))

    selected = np.concatenate(selected)
    selected = np.sort(selected)

    ref = adata[selected].copy()
    X_ref = get_rep(ref)
    labels_ref = ref.obs["cell_type_broad"].astype(str).to_numpy()

    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(X_ref)

    return nn, labels_ref


def transfer_labels(nn, labels_ref, X_query):
    _, idx = nn.kneighbors(np.asarray(X_query, dtype=np.float32), n_neighbors=1)
    return labels_ref[idx[:, 0]]


def train_and_predict_cellflow(adata, target_condition):
    control_condition = infer_control_condition(target_condition)

    adata_train_full = adata[adata.obs["condition"].astype(str) != target_condition].copy()
    train_idx = subsample_indices_by_condition(
        adata_train_full,
        max_per_condition=MAX_TRAIN_PER_CONDITION,
        seed=SEED,
    )
    adata_train = adata_train_full[train_idx].copy()
    adata_train.uns = adata.uns.copy()

    adata_true = adata[adata.obs["condition"].astype(str) == target_condition].copy()
    adata_ctrl = adata[adata.obs["condition"].astype(str) == control_condition].copy()
    adata_ctrl = subsample_adata(adata_ctrl, MAX_PRED_CELLS, seed=SEED)
    adata_ctrl.uns = adata.uns.copy()

    print("train cells:", adata_train.n_obs)
    print("true cells:", adata_true.n_obs)
    print("ctrl pred cells:", adata_ctrl.n_obs)

    cf = CellFlow(adata_train, solver="otfm")

    cf.prepare_data(
        sample_rep="X_aligned",
        control_key="is_control",
        perturbation_covariates={
            "genetic_perturbation": ("gene_target_1", "gene_target_2")
        },
        perturbation_covariate_reps={
            "genetic_perturbation": "gene_embeddings"
        },
        sample_covariates=("logtime",),
        split_covariates=["timepoint"],
        max_combination_length=2,
        null_value=0.0,
    )

    layers_before_pool = {
        "genetic_perturbation": {
            "layer_type": "mlp",
            "dims": [256, 256],
            "dropout_rate": 0.0,
        },
        "logtime": {
            "layer_type": "mlp",
            "dims": [256, 256],
            "dropout_rate": 0.0,
        },
    }

    layers_after_pool = {
        "layer_type": "mlp",
        "dims": [512, 512],
        "dropout_rate": 0.0,
    }

    match_fn = functools.partial(
        match_linear,
        epsilon=0.5,
        tau_a=1.0,
        tau_b=1.0,
    )

    cf.prepare_model(
        condition_mode="deterministic",
        regularization=0.0,
        pooling="attention_token",
        layers_before_pool=layers_before_pool,
        layers_after_pool=layers_after_pool,
        condition_embedding_dim=128,
        cond_output_dropout=0.9,
        hidden_dims=[512, 512],
        decoder_dims=[1024, 1024],
        probability_path={"constant_noise": 0.5},
        match_fn=match_fn,
    )

    print("Training CellFlow...")
    cf.train(
        num_iterations=NUM_ITERATIONS,
        batch_size=BATCH_SIZE,
        callbacks=[],
        valid_freq=10**12,
    )

    covariate_data = adata_true.obs.drop_duplicates(subset=["condition"]).copy()

    print("Predicting CellFlow...")
    preds = cf.predict(
        adata=adata_ctrl,
        sample_rep="X_aligned",
        condition_id_key="condition",
        covariate_data=covariate_data,
    )

    if target_condition in preds:
        pred_x = np.squeeze(preds[target_condition])
    else:
        key = list(preds.keys())[0]
        print(f"[WARN] target condition not found in preds; using key={key}")
        pred_x = np.squeeze(preds[key])

    pred_x = np.asarray(pred_x, dtype=np.float32)

    out_dir = OUT_ROOT / target_condition
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_path = out_dir / f"cellflow_pred_{target_condition}.h5ad"

    obs = pd.DataFrame(
        {"condition": [target_condition] * pred_x.shape[0]},
        index=[f"cellflow_{target_condition}_{i}" for i in range(pred_x.shape[0])],
    )

    adata_pred = ad.AnnData(
        X=np.zeros((pred_x.shape[0], adata.n_vars), dtype=np.float32),
        obs=obs,
    )
    adata_pred.var_names = adata.var_names.copy()
    adata_pred.obsm["X_aligned"] = pred_x
    adata_pred.write_h5ad(pred_path)

    return pred_path, pred_x, adata_true


def main():
    print("Loading:", DATA_PATH)
    adata = ad.read_h5ad(DATA_PATH)

    flowbox_summary = pd.read_csv(FLOWBOX_SUMMARY_CSV)
    target_conditions = flowbox_summary["target_condition"].astype(str).tolist()

    rows = []

    for i, target_condition in enumerate(target_conditions, 1):
        print("\n" + "=" * 100)
        print(f"[{i}/{len(target_conditions)}] CellFlow held-out: {target_condition}")
        print("=" * 100)

        try:
            pred_path, X_pred, adata_true = train_and_predict_cellflow(
                adata,
                target_condition,
            )

            X_true = get_rep(adata_true)
            true_labels = adata_true.obs["cell_type_broad"].astype(str).to_numpy()

            nn, labels_ref = make_reference_for_label_transfer(
                adata,
                exclude_condition=target_condition,
            )
            pred_labels = transfer_labels(nn, labels_ref, X_pred)

            row = {
                "model": "CellFlow",
                "target_condition": target_condition,
                "control_condition": infer_control_condition(target_condition),
                "n_true_cells": int(X_true.shape[0]),
                "n_pred_cells": int(X_pred.shape[0]),
                "e_distance_X_aligned": energy_distance_nd(X_true, X_pred, MAX_EDIST_N, SEED),
                "rmse_mean_X_aligned": rmse_mean(X_true, X_pred),
                "fraction_overlap": fraction_overlap(true_labels, pred_labels),
                "prediction_path": str(pred_path),
            }

            print("CellFlow result:")
            print(json.dumps(row, indent=2, ensure_ascii=False))

            rows.append(row)

            pd.DataFrame(rows).to_csv(OUT_CELLFLOW_CSV, index=False)

        except Exception as e:
            print(f"[FAILED] {target_condition}: {repr(e)}")
            rows.append({
                "model": "CellFlow",
                "target_condition": target_condition,
                "control_condition": infer_control_condition(target_condition),
                "n_true_cells": np.nan,
                "n_pred_cells": np.nan,
                "e_distance_X_aligned": np.nan,
                "rmse_mean_X_aligned": np.nan,
                "fraction_overlap": np.nan,
                "prediction_path": "",
                "error": repr(e),
            })
            pd.DataFrame(rows).to_csv(OUT_CELLFLOW_CSV, index=False)

    cellflow_df = pd.DataFrame(rows)
    cellflow_df.to_csv(OUT_CELLFLOW_CSV, index=False)

    print("\nSaved CellFlow table:", OUT_CELLFLOW_CSV)
    print(cellflow_df.to_string(index=False))

    if FLOWBOX_BASELINE_CSV.exists():
        base_df = pd.read_csv(FLOWBOX_BASELINE_CSV)
        all_df = pd.concat([base_df, cellflow_df], ignore_index=True)
        all_df = all_df.sort_values(["target_condition", "e_distance_X_aligned"]).reset_index(drop=True)
        all_df.to_csv(OUT_FINAL_CSV, index=False)

        mean_tbl = (
            all_df
            .dropna(subset=["e_distance_X_aligned"])
            .groupby("model")
            .agg(
                mean_e_distance=("e_distance_X_aligned", "mean"),
                median_e_distance=("e_distance_X_aligned", "median"),
                mean_rmse=("rmse_mean_X_aligned", "mean"),
                mean_fraction_overlap=("fraction_overlap", "mean"),
                n_conditions=("target_condition", "nunique"),
            )
            .sort_values("mean_e_distance")
            .reset_index()
        )

        mean_tbl.to_csv(OUT_FINAL_MEAN_CSV, index=False)

        print("\nSaved final all-model table:", OUT_FINAL_CSV)
        print("\nMean by model:")
        print(mean_tbl.to_string(index=False))
        print("\nSaved final mean table:", OUT_FINAL_MEAN_CSV)


if __name__ == "__main__":
    main()
