# -*- coding: utf-8 -*-
"""
Export FlowBox best_model.pkl predictions to a CellFlow-compatible h5ad,
and recompute a fair pilot comparison table on the SAME pilot evaluation set.

Defaults are aligned with the current FlowBox run discussed in chat:
- latent_dim = 16
- n_tokens = 16
- token_dim = 16
- num_flow_layers = 4
- num_potential_layers = 3
- num_heads = 4
- num_scales = 3
- direction_weight_max = 1.5
- max_guidance_ratio = 0.45
- cond_dropout_rate = 0.05
- ranking_margin = 1.0
- gamma = 0.5
- endpoint_alignment_weight = 0.35
- gate_reg_weight = 0.015
- rollout_steps_train = 2
- warmup_steps = 2800
- ema_decay = 0.99

It predicts on the pilot control population for the matched control condition,
exports an h5ad with obsm['X_aligned'], transfers labels using the pilot train reference,
and then recomputes the model comparison summary together with CellFlow/baselines.
"""

import os
import re
import sys
import math
import json
import hashlib
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad
from sklearn.metrics import pairwise_distances
#!/usr/bin/env python3
import os
import sys

# Make the script runnable from docs/cellflow_extensions or any subdirectory
_THIS_FILE = os.path.abspath(__file__)
_THIS_DIR = os.path.dirname(_THIS_FILE)
REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
for _p in (REPO_ROOT, SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
from pathlib import Path
import pickle

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances

from cellflow.preprocessing import compute_wknn, transfer_labels
# Reuse the same label-transfer utilities as CellFlow evaluation
from cellflow.preprocessing import compute_wknn, transfer_labels

# Make local imports robust
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

try:
    from gf0415 import FlowBoxModel, FlowBoxTrainer
except Exception as e:
    raise RuntimeError(
        "Cannot import gf0415_earlystop.py. Put this script in the same directory as gf0415_earlystop.py, "
        "or add that directory to PYTHONPATH."
    ) from e


def _normalize_runtime_path(path):
    if path is None:
        return path
    path = str(path).strip().strip('"').strip("'")
    if os.name != 'nt':
        m = re.match(r'^([A-Za-z]):[\\/](.*)$', path)
        if m:
            drive = m.group(1).lower()
            rest = m.group(2).replace('\\', '/')
            return f'/mnt/{drive}/{rest}'
    return path


def _stable_seed_from_text(text):
    h = hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
    return int(h, 16)


def _deterministic_vec(token, dim, scale=1.0):
    rng = np.random.RandomState(_stable_seed_from_text(token))
    v = rng.randn(dim).astype(np.float32)
    n = np.linalg.norm(v) + 1e-8
    return scale * (v / n)


def _parse_condition(cond):
    parts = str(cond).split("_")
    tp = None
    if len(parts) >= 3 and re.fullmatch(r"\d+", parts[-1]):
        tp = int(parts[-1])
        core = parts[:-1]
    else:
        core = parts
    if len(core) == 0:
        g1, g2 = "control", "control"
    elif len(core) == 1:
        g1, g2 = core[0], "control"
    else:
        g1, g2 = core[0], core[1]
    return g1, g2, tp


def _infer_timepoint_from_condition(cond):
    m = re.search(r'(\d+)$', str(cond))
    return m.group(1) if m else None


def _is_control_condition_name(cond):
    cond = str(cond).lower()
    return any(tok in cond for tok in [
        'control', 'ctrl', 'wildtype', 'wt', 'unperturbed', 'mock', 'vehicle'
    ])


def infer_matching_control_condition(all_conditions, heldout_condition):
    all_conditions = [str(c) for c in all_conditions]
    all_set = set(all_conditions)
    tp = _infer_timepoint_from_condition(heldout_condition)

    candidates = []
    if tp is not None:
        candidates.extend([
            f'control_control_{tp}',
            f'ctrl_ctrl_{tp}',
            f'wildtype_wildtype_{tp}',
            f'wt_wt_{tp}',
            f'unperturbed_unperturbed_{tp}',
            f'mock_mock_{tp}',
        ])

    for cand in candidates:
        if cand in all_set:
            return cand

    matched_ctrl = [c for c in all_conditions if _is_control_condition_name(c)]
    if tp is not None:
        matched_tp = [c for c in matched_ctrl if str(c).endswith(f'_{tp}')]
        if matched_tp:
            return matched_tp[0]
    return matched_ctrl[0] if matched_ctrl else None


def _time_features(tp, dim):
    if dim <= 0:
        return np.zeros((0,), dtype=np.float32)
    if tp is None:
        tp = 0.0
    t = float(tp) / 48.0
    feats = []
    n_freq = max(1, dim // 2)
    for k in range(n_freq):
        freq = 2.0 ** k
        feats.append(np.sin(freq * math.pi * t))
        feats.append(np.cos(freq * math.pi * t))
    feats = np.array(feats[:dim], dtype=np.float32)
    if len(feats) < dim:
        feats = np.pad(feats, (0, dim - len(feats)))
    return feats


def structured_condition_embedding(cond, cond_dim):
    g1, g2, tp = _parse_condition(cond)
    d_time = min(16, max(8, cond_dim // 8))
    d_rem = cond_dim - d_time
    d1 = d_rem // 3
    d2 = d_rem // 3
    d3 = d_rem - d1 - d2
    v1 = _deterministic_vec(f"gene::{g1}", d1, scale=1.0)
    v2 = _deterministic_vec(f"gene::{g2}", d2, scale=1.0)
    pair_key = "::".join(sorted([g1, g2]))
    vp = _deterministic_vec(f"pair::{pair_key}", d3, scale=1.0)
    vt = _time_features(tp, d_time)
    emb = np.concatenate([v1, v2, vp, vt], axis=0).astype(np.float32)
    n = np.linalg.norm(emb) + 1e-8
    emb = emb / n
    return emb.astype(np.float32)


def energy_distance_nd(x: np.ndarray, y: np.ndarray, max_n: int = 2000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    if x.shape[0] > max_n:
        x = x[rng.choice(x.shape[0], max_n, replace=False)]
    if y.shape[0] > max_n:
        y = y[rng.choice(y.shape[0], max_n, replace=False)]
    d_xy = pairwise_distances(x, y, metric="euclidean").mean()
    d_xx = pairwise_distances(x, x, metric="euclidean").mean()
    d_yy = pairwise_distances(y, y, metric="euclidean").mean()
    return float(2 * d_xy - d_xx - d_yy)


def fraction_overlap_score(true_labels: pd.Series, pred_labels: pd.Series) -> float:
    true_frac = true_labels.value_counts(normalize=True).rename("true")
    pred_frac = pred_labels.value_counts(normalize=True).rename("pred")
    df = pd.concat([true_frac, pred_frac], axis=1).fillna(0)
    return float(np.minimum(df["true"], df["pred"]).sum())


def save_fraction_table(true_labels: pd.Series, pred_labels: pd.Series, out_csv: str):
    true_frac = true_labels.value_counts(normalize=True).rename("true_fraction")
    pred_frac = pred_labels.value_counts(normalize=True).rename("pred_fraction")
    df = (
        pd.concat([true_frac, pred_frac], axis=1)
        .fillna(0)
        .reset_index()
        .rename(columns={"index": "cell_type_broad"})
        .sort_values("true_fraction", ascending=False)
    )
    df.to_csv(out_csv, index=False)
    return df


def make_trainer(args):
    model = FlowBoxModel(
        gene_dim=args.gene_dim,
        latent_dim=args.latent_dim,
        condition_dim=args.cond_dim,
        hidden_dims=(256, 256),
        encoder_hidden=(512, 256),
        decoder_hidden=(256, 512),
        time_embed_dim=256,
        gamma=args.gamma,
        enable_dissipation=True,
        use_latent_bottleneck=True,
        dropout_rate=0.1,
        direction_weight_max=args.direction_weight_max,
        max_guidance_ratio=args.max_guidance_ratio,
        n_tokens=args.n_tokens,
        token_dim=args.token_dim,
        num_flow_layers=args.num_flow_layers,
        num_potential_layers=args.num_potential_layers,
        num_heads=args.num_heads,
        num_scales=args.num_scales,
        cond_dropout_rate=args.cond_dropout_rate,
    )
    trainer = FlowBoxTrainer(
        model=model,
        learning_rate=2e-4,
        weight_decay=1e-4,
        ranking_margin=args.margin,
        gamma=args.gamma,
        warmup_steps=args.warmup_steps,
        ema_decay=args.ema_decay,
        endpoint_alignment_weight=args.endpoint_alignment_weight,
        gate_reg_weight=args.gate_reg_weight,
        rollout_steps_train=args.rollout_steps_train,
        seed=args.seed,
    )
    return trainer


def main():
    parser = argparse.ArgumentParser(description="Export FlowBox best checkpoint to CellFlow-compatible h5ad and recompute pilot comparison.")
    parser.add_argument("--pilot_path", type=str, default="data/zebrafish_cellflow_pilot_500.h5ad")
    parser.add_argument("--checkpoint_path", type=str, default="./flowbox_results_earlystop/train_only_enabled/best_model.pkl")
    parser.add_argument("--target_condition", type=str, default="cdx4_cdx1a_36")
    parser.add_argument("--out_dir", type=str, default="./outputs")
    parser.add_argument("--flowbox_pred_name", type=str, default="flowbox_best_pred_cdx4_cdx1a_36.h5ad")
    parser.add_argument("--flowbox_fraction_name", type=str, default="flowbox_best_fraction_compare.csv")
    parser.add_argument("--summary_name", type=str, default="pilot_model_compare_summary_with_flowbox.csv")
    parser.add_argument("--n_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    # architecture/trainer defaults matching current run
    parser.add_argument("--gene_dim", type=int, default=2000)
    parser.add_argument("--latent_dim", type=int, default=16)
    parser.add_argument("--cond_dim", type=int, default=16)
    parser.add_argument("--n_tokens", type=int, default=16)
    parser.add_argument("--token_dim", type=int, default=16)
    parser.add_argument("--num_flow_layers", type=int, default=4)
    parser.add_argument("--num_potential_layers", type=int, default=3)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_scales", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--endpoint_alignment_weight", type=float, default=0.35)
    parser.add_argument("--gate_reg_weight", type=float, default=0.015)
    parser.add_argument("--max_guidance_ratio", type=float, default=0.45)
    parser.add_argument("--rollout_steps_train", type=int, default=2)
    parser.add_argument("--cond_dropout_rate", type=float, default=0.05)
    parser.add_argument("--warmup_steps", type=int, default=2800)
    parser.add_argument("--ema_decay", type=float, default=0.99)
    parser.add_argument("--direction_weight_max", type=float, default=1.50)
    parser.add_argument("--include_cellflow", action="store_true", default=False)
    parser.add_argument("--cellflow_pred_path", type=str, default="./outputs/cellflow_pilot_pred_cdx4_cdx1a_36.h5ad")
    parser.add_argument("--identity_pred_path", type=str, default="./outputs/identity_pred_cdx4_cdx1a_36.h5ad")
    parser.add_argument("--ko_mean_pred_path", type=str, default="./outputs/ko_mean_pred_cdx4_cdx1a_36.h5ad")
    parser.add_argument("--time_mean_pred_path", type=str, default="./outputs/time_mean_pred_cdx4_cdx1a_36.h5ad")
    parser.add_argument("--pred_batch_size", type=int, default=256)
    parser.add_argument("--max_pred_cells", type=int, default=None)
    parser.add_argument("--pred_seed", type=int, default=123)
    args = parser.parse_args()
    # Read number of control cells from environment variable (default 10000)
    n_pred_cells = int(os.environ.get("SCFLOWBOX_N_PRED_CELLS", "10000"))
    if args.max_pred_cells is None:
        args.max_pred_cells = n_pred_cells

    args.pilot_path = _normalize_runtime_path(args.pilot_path)
    args.checkpoint_path = _normalize_runtime_path(args.checkpoint_path)
    args.cellflow_pred_path = _normalize_runtime_path(args.cellflow_pred_path)
    args.identity_pred_path = _normalize_runtime_path(args.identity_pred_path)
    args.ko_mean_pred_path = _normalize_runtime_path(args.ko_mean_pred_path)
    args.time_mean_pred_path = _normalize_runtime_path(args.time_mean_pred_path)

    out_dir = Path(_normalize_runtime_path(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    if not os.path.exists(args.pilot_path):
        raise FileNotFoundError(f"Pilot h5ad not found: {args.pilot_path}")
    if not os.path.exists(args.checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint_path}")

    print(f"Loading pilot data: {args.pilot_path}")
    adata = ad.read_h5ad(args.pilot_path)
    all_conditions = adata.obs["condition"].astype(str).tolist()
    control_condition = infer_matching_control_condition(all_conditions, args.target_condition)
    if control_condition is None:
        raise RuntimeError(f"Cannot infer matching control for target condition: {args.target_condition}")

    adata_train = adata[adata.obs["condition"] != args.target_condition].copy()
    adata_true = adata[adata.obs["condition"] == args.target_condition].copy()
    adata_ctrl = adata[adata.obs["condition"] == control_condition].copy()

    # Avoid predicting all control cells at once. Use a fixed subset for fair, reproducible evaluation.
    if getattr(args, "max_pred_cells", None) is not None and args.max_pred_cells > 0 and adata_ctrl.n_obs > args.max_pred_cells:
        rng = np.random.default_rng(args.pred_seed)
        keep_idx = rng.choice(adata_ctrl.n_obs, size=args.max_pred_cells, replace=False)
        keep_idx = np.sort(keep_idx)
        adata_ctrl = adata_ctrl[keep_idx].copy()
        print(f"Subsampled control cells for prediction: {adata_ctrl.n_obs} / max_pred_cells={args.max_pred_cells}")

    print(f"target_condition: {args.target_condition}")
    print(f"control_condition: {control_condition}")
    print(f"train cells: {adata_train.n_obs} | true cells: {adata_true.n_obs} | ctrl cells: {adata_ctrl.n_obs}")

    cond_emb = structured_condition_embedding(args.target_condition, args.cond_dim)
    cond_emb = np.repeat(cond_emb[None, :], adata_ctrl.n_obs, axis=0).astype(np.float32)
    x_source = np.asarray(adata_ctrl.obsm["X_aligned"], dtype=np.float32)

    trainer = make_trainer(args)

    # ============================================================
    # PATCH: FlowBox second-tune checkpoints were trained on
    # X_aligned space, not raw 2000-gene X.
    # Therefore x_source must be 100-dim X_aligned before init_model.
    # ============================================================
    if "X_aligned" in adata_ctrl.obsm:
        print("[PATCH] Using adata_ctrl.obsm['X_aligned'] as x_source for FlowBox export.")
        x_source = np.asarray(adata_ctrl.obsm["X_aligned"], dtype=np.float32)
        gene_dim = x_source.shape[1]
        print(f"[PATCH] x_source shape = {x_source.shape}; gene_dim reset to {gene_dim}")
    else:
        print("[PATCH WARNING] X_aligned not found in adata_ctrl.obsm; using existing x_source.")
        gene_dim = x_source.shape[1]
        print(f"[PATCH WARNING] x_source shape = {x_source.shape}; gene_dim = {gene_dim}")


    # ============================================================
    # PATCH-2: force init_model to initialize on 100-dim X_aligned.
    # The second-tune checkpoint expects x with shape [batch, 100].
    # ============================================================

    # ============================================================
    # PATCH-4: final benchmark uses exactly 5000 predicted cells.
    # If there are more than 5000 source/control cells, subsample
    # x_source and cond_emb before prediction.
    # ============================================================
    n_export_cells = n_pred_cells
    if len(x_source) > n_export_cells:
        rng = np.random.default_rng(0)
        export_idx = rng.choice(len(x_source), size=n_export_cells, replace=False)
        x_source = x_source[export_idx]
        cond_emb = cond_emb[export_idx]
        print(f"[PATCH-4] Subsampled x_source/cond_emb to {n_export_cells} cells for final benchmark.")
    else:
        print(f"[PATCH-4] Using all {len(x_source)} source cells.")

    x_init_sample = np.asarray(x_source[: min(len(x_source), 8)], dtype=np.float32)
    if x_init_sample.ndim != 2:
        raise ValueError(f"x_init_sample must be 2D, got {x_init_sample.shape}")
    print(f"[PATCH-2] x_init_sample shape for init_model = {x_init_sample.shape}")


    # ============================================================
    # PATCH-3: force trainer/model dimension attributes to X_aligned dim.
    # init_model may internally create dummy inputs from trainer.gene_dim.
    # ============================================================
    for _obj_name, _obj in [
        ("trainer", trainer),
        ("trainer.model", getattr(trainer, "model", None)),
    ]:
        if _obj is None:
            continue
        for _attr in ["gene_dim", "input_dim", "n_genes", "num_genes", "dim"]:
            if hasattr(_obj, _attr):
                try:
                    print(f"[PATCH-3] setting {_obj_name}.{_attr} = {gene_dim}")
                    setattr(_obj, _attr, gene_dim)
                except Exception as e:
                    print(f"[PATCH-3 WARNING] failed setting {_obj_name}.{_attr}: {e}")

    print("[DEBUG EXPORT] x_source before init_model:", getattr(x_source, "shape", None), type(x_source))
    print("[DEBUG EXPORT] x_source init slice:", getattr(x_source[: min(8, len(x_source))], "shape", None))
    print("[DEBUG EXPORT] cond_emb init slice:", getattr(cond_emb[: min(8, len(cond_emb))], "shape", None))
    trainer.init_model(
        x_source[: min(8, len(x_source))],
        cond_emb[: min(8, len(cond_emb))],
    )
    extra = trainer.load_checkpoint(args.checkpoint_path)
    print(f"Loaded checkpoint: {args.checkpoint_path}")
    print(f"Checkpoint extra: {extra}")

    print(f"Predicting X_aligned in batches: n={len(x_source)}, batch_size={args.pred_batch_size} ...")
    pred_chunks = []
    bsz = int(args.pred_batch_size)
    if bsz <= 0:
        bsz = len(x_source)

    for start in range(0, len(x_source), bsz):
        end = min(start + bsz, len(x_source))
        print(f"  predict batch {start}:{end}")
        pred_chunk = trainer.predict(
            x_source[start:end],
            cond_emb[start:end],
            n_steps=args.n_steps,
        )
        pred_chunks.append(np.asarray(pred_chunk, dtype=np.float32))

    pred_x = np.concatenate(pred_chunks, axis=0)
    print("Prediction done:", pred_x.shape)

    flowbox_pred_path = out_dir / args.flowbox_pred_name
    flowbox_fraction_path = out_dir / args.flowbox_fraction_name

    obs = pd.DataFrame(
        {"condition": [args.target_condition] * pred_x.shape[0]},
        index=[f"{args.target_condition}_{i}" for i in range(pred_x.shape[0])],
    )
    adata_pred = ad.AnnData(
        X=np.zeros((pred_x.shape[0], adata_train.n_vars), dtype=np.float32),
        obs=obs,
    )
    adata_pred.var_names = adata_train.var_names.copy()
    adata_pred.obsm["X_aligned"] = np.asarray(pred_x, dtype=np.float32)

    compute_wknn(
        ref_adata=adata_train,
        query_adata=adata_pred,
        n_neighbors=1,
        ref_rep_key="X_aligned",
        query_rep_key="X_aligned",
    )
    transfer_labels(
        query_adata=adata_pred,
        ref_adata=adata_train,
        label_key="cell_type_broad",
    )

    adata_pred.write_h5ad(flowbox_pred_path)
    df_frac = save_fraction_table(
        adata_true.obs["cell_type_broad"],
        adata_pred.obs["cell_type_broad_transfer"],
        str(flowbox_fraction_path),
    )

    print(f"Saved FlowBox prediction: {flowbox_pred_path}")
    print(f"Saved FlowBox fraction table: {flowbox_fraction_path}")
    print(df_frac.head(20).to_string(index=False))

    rows = []
    pred_specs = [
        ("FlowBox", str(flowbox_pred_path), "cell_type_broad_transfer"),
        ("Identity", args.identity_pred_path, "cell_type_broad_transfer"),
        ("KO-mean", args.ko_mean_pred_path, "cell_type_broad_transfer"),
        ("Time-mean", args.time_mean_pred_path, "cell_type_broad_transfer"),
    ]
    if args.include_cellflow:
        pred_specs.insert(1, ("CellFlow", args.cellflow_pred_path, "cell_type_broad_transfer"))

    for model_name, pred_path, label_key in pred_specs:
        if not pred_path or not os.path.exists(pred_path):
            print(f"[SKIP] missing prediction file for {model_name}: {pred_path}")
            continue
        pred_adata = ad.read_h5ad(pred_path)
        if "X_aligned" not in pred_adata.obsm:
            print(f"[SKIP] no X_aligned in {pred_path}")
            continue
        if label_key not in pred_adata.obs.columns:
            print(f"[SKIP] no {label_key} in {pred_path}")
            continue

        ed = energy_distance_nd(
            np.asarray(adata_true.obsm["X_aligned"]),
            np.asarray(pred_adata.obsm["X_aligned"]),
            max_n=2000,
            seed=args.seed,
        )
        frac_overlap = fraction_overlap_score(
            adata_true.obs["cell_type_broad"],
            pred_adata.obs[label_key],
        )
        rows.append({
            "model": model_name,
            "target_condition": args.target_condition,
            "n_true_cells": int(adata_true.n_obs),
            "n_pred_cells": int(pred_adata.n_obs),
            "e_distance_X_aligned": float(ed),
            "fraction_overlap": float(frac_overlap),
            "checkpoint_path": str(args.checkpoint_path) if model_name == "FlowBox" else "",
        })

    if not rows:
        raise RuntimeError("No valid prediction files found to summarize.")

    df_summary = pd.DataFrame(rows).sort_values("e_distance_X_aligned", ascending=True)
    summary_path = out_dir / args.summary_name
    df_summary.to_csv(summary_path, index=False)

    print(f"Saved summary: {summary_path}")
    print(df_summary.to_string(index=False))

    report = {
        "target_condition": args.target_condition,
        "control_condition": control_condition,
        "checkpoint_path": args.checkpoint_path,
        "flowbox_pred_path": str(flowbox_pred_path),
        "flowbox_fraction_path": str(flowbox_fraction_path),
        "summary_path": str(summary_path),
        "rows": rows,
    }
    with open(out_dir / "flowbox_export_and_compare_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
