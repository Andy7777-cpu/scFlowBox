"""Input validation and held-out evaluation for the Norman2019 experiments."""

import json
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def targets(cond):
    parts = cond.split("+")
    if len(parts) > 2 or not all(parts) or cond == "ctrl+ctrl":
        raise ValueError(f"Expected ctrl, a single target, or a pair. Got {cond!r}")
    return tuple(sorted(x for x in parts if x != "ctrl"))


def read_split(data_dir, split):
    train, test = [
        ad.read_h5ad(data_dir / f"adata_{which}_pca_50_split_{split}.h5ad")
        for which in ("train", "test")
    ]
    if not train.var_names.is_unique or not train.var_names.equals(test.var_names):
        raise ValueError("Train and test must share unique gene IDs in the same order")
    if "gene_name" not in train.var or train.var["gene_name"].isna().any():
        raise ValueError("Provide training var['gene_name'] with target gene symbols")
    for name, matrix in (("train", train), ("test", test)):
        if "condition" not in matrix.obs or matrix.obs["condition"].isna().any():
            raise ValueError(f"Missing {name} obs['condition'] labels")
        if matrix.X is None or "X_pca" not in matrix.obsm:
            raise ValueError(f"Provide {name} X and obsm['X_pca']")
        if not np.isfinite(matrix.obsm["X_pca"]).all():
            raise ValueError(f"Non-finite {name} PCA scores")
        values = matrix.X.data if sparse.issparse(matrix.X) else matrix.X
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {name} expression values")
        labels = set(matrix.obs["condition"].astype(str))
        if "ctrl" not in labels or len(labels) < 2:
            raise ValueError(f"{name} needs ctrl cells and at least one perturbed condition")
    if "PCs" not in train.varm or "X_mean" not in train.varm:
        raise ValueError("Missing training varm['PCs'] or varm['X_mean']")
    dim = train.obsm["X_pca"].shape[1]
    if (dim < 1 or test.obsm["X_pca"].shape[1] != dim or train.varm["PCs"].shape != (train.n_vars, dim)
            or np.asarray(train.varm["X_mean"]).size != train.n_vars):
        raise ValueError("Inconsistent PCA dimensions, loading matrix, or training means")
    if not all(np.isfinite(train.varm[k]).all() for k in ("PCs", "X_mean")):
        raise ValueError("Non-finite training loadings or means")
    train_targets = {targets(c) for c in train.obs["condition"].astype(str).unique() if c != "ctrl"}
    seen = {g[0] for g in train_targets if len(g) == 1}
    held_out = sorted(set(test.obs["condition"].astype(str)) - {"ctrl"})
    task_map = {task: [] for task in ("unseensingle", "comboseen0", "comboseen1", "comboseen2")}
    encountered = set()
    for c in held_out:
        genes = targets(c)
        if genes in train_targets or genes in encountered:
            raise ValueError(f"Duplicate or training perturbation in test data: {c}")
        encountered.add(genes)
        key = "unseensingle" if len(genes) == 1 else f"comboseen{sum(g in seen for g in genes)}"
        task_map[key].append(c)
    if "condition_name" not in test.obs:
        test.obs["condition_name"] = test.obs["condition"].astype(str)
    missing = set(g for group in train_targets | encountered for g in group) - set(train.var["gene_name"].astype(str))
    if missing:
        warnings.warn(f"{len(missing)} targets absent from gene_name receive zero loading vectors.", stacklevel=2)
    if dim != 50 or sum(test.obs["condition"] == "ctrl") != 500:
        warnings.warn("Nonstandard split. Published runs used 50 PCs and 500 test controls.", stacklevel=2)
    return train, test, task_map


def prepare_context(train, test, tasks):
    from train_eval_norman_h100 import build_train_gene_condition_encoder, to_dense

    obs = train.obs["condition"].astype(str).to_numpy()
    conds = sorted(set(obs) - {"ctrl"})
    encode, dim = build_train_gene_condition_encoder(train, conds)
    ctrl = np.flatnonzero(obs == "ctrl")
    by_cond = {c: np.flatnonzero(obs == c) for c in conds}

    def gene_mean(idx):
        return to_dense(train.X[idx]).astype(np.float32).mean(0)

    pool = np.asarray(test.obsm["X_pca"], dtype=np.float32)[test.obs["condition"].astype(str).to_numpy() == "ctrl"]
    take = np.random.default_rng(1).choice(len(pool), size=min(500, len(pool)), replace=False)
    return {
        "test": test, "tasks": tasks, "ctrl_base": pool[take], "encode": encode, "cond_dim": dim,
        "pcs": np.asarray(train.varm["PCs"], dtype=np.float32),
        "x_mean": np.asarray(train.varm["X_mean"], dtype=np.float32).reshape(-1),
        "ctrl_mu_x": gene_mean(ctrl),
        "pert_ref_x": np.mean([gene_mean(by_cond[c]) for c in conds], axis=0),
        "train_index": {
            "X": np.asarray(train.obsm["X_pca"], dtype=np.float32), "ctrl_idx": ctrl,
            "pert_by_cond": by_cond, "cond_to_emb": {c: encode(c) for c in conds}, "conditions": conds,
        },
    }


def make_evaluator(ctx, split, out, save_predictions=False):
    """Score end-of-training predictions using the distributed split-level metric routines."""
    import flax
    import jax.numpy as jnp
    from systema_official_lab import norman_deg20, rows_from_profiles
    from systema_official_metrics import centroid_accuracy
    from train_eval_norman_h100 import (
        energy_distance_l2, energy_distance_sq_exact, get_deg50_mask,
        make_jit_predictor, mmd_rbf, r2_mean, safe_pearson, to_dense,
    )

    test = ctx["test"]
    obs = test.obs["condition"].astype(str).to_numpy()
    task_of = {c: t for t, group in ctx["tasks"].items() for c in group}
    conds = list(task_of)
    ctrl_mean, ref = ctx["ctrl_mu_x"], ctx["pert_ref_x"]
    pc_test = np.asarray(test.obsm["X_pca"], dtype=np.float32)
    pcs, offset = ctx["pcs"], ctx["x_mean"]
    ctrl = jnp.asarray(ctx["ctrl_base"])

    def evaluate(trainer, step):
        # Only the EMA parameter tree is serialized. The optimizer is not a restart checkpoint.
        (out / "params.msgpack").write_bytes(flax.serialization.to_bytes(trainer._params))
        metadata = {
            "updates": step, "inference_steps": 80, "training_conditions": ctx["train_index"]["conditions"],
            "guidance_ratio_cap": float(trainer._dynamic_guidance_ratio_cap),
            "condition_dim": ctx["cond_dim"], "state_dim": int(pc_test.shape[1]),
        }
        (out / "inference.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        rollout = make_jit_predictor(trainer, n_steps=80)
        obs_gene, pred_gene, obs_pc, pred_pc, counts = {}, {}, {}, {}, {}
        rows, predictions = [], []
        for task, group in ctx["tasks"].items():
            for i, c in enumerate(group):
                idx = np.flatnonzero(obs == c)
                counts[c] = len(idx)
                z, x = pc_test[idx], to_dense(test.X[idx]).astype(np.float32)
                zh = np.asarray(rollout(ctrl, jnp.asarray(ctx["encode"](c))), dtype=np.float32)
                if not np.isfinite(zh).all():
                    raise FloatingPointError(f"Non-finite predicted state for {c}")
                if save_predictions:
                    predictions.append(zh)
                xh = zh @ pcs.T + offset
                obs_pc[c], pred_pc[c] = z.mean(0), zh.mean(0)
                a, b = x.mean(0), xh.mean(0)
                obs_gene[c], pred_gene[c] = a, b
                mask = get_deg50_mask(test, test.var_names, c)
                std, std_hat = z.std(0), zh.std(0)
                if mask.all() and test.n_vars > 50 and not any(row["deg50_n"] == test.n_vars for row in rows):
                    warnings.warn("Unmatched DEG50 annotation. Check deg50_n before interpreting metrics.", stacklevel=2)
                rows.append(dict(
                    split=split, task=task, combination=c, n_true=len(idx),
                    encoded_r2=r2_mean(obs_pc[c], pred_pc[c]),
                    encoded_e_dist_sq=energy_distance_sq_exact(z, zh),
                    encoded_e_dist_l2=energy_distance_l2(z, zh, max_n=256, seed=1 + i),
                    encoded_mmd=mmd_rbf(z, zh, max_n=256, seed=1 + i),
                    decoded_r2=r2_mean(a, b),
                    decoded_e_dist_sq=energy_distance_sq_exact(x, xh),
                    decoded_e_dist_l2=energy_distance_l2(x, xh, max_n=192, seed=1 + i),
                    deg50_n=int(mask.sum()),
                    deg50_r2=r2_mean(a[mask], b[mask]),
                    deg50_e_dist_sq=energy_distance_sq_exact(x[:, mask], xh[:, mask]),
                    deg50_e_dist_l2=energy_distance_l2(x[:, mask], xh[:, mask], max_n=256, seed=1 + i),
                    r_ctrl_all=safe_pearson(a - ctrl_mean, b - ctrl_mean),
                    sys_r_all=safe_pearson(a - ref, b - ref),
                    r_ctrl_deg50=safe_pearson((a - ctrl_mean)[mask], (b - ctrl_mean)[mask]),
                    sys_r_deg50=safe_pearson((a - ref)[mask], (b - ref)[mask]),
                    encoded_std_mae=float(np.abs(std - std_hat).mean()),
                    encoded_std_r=safe_pearson(std, std_hat),
                ))
        if save_predictions:
            np.savez_compressed(out / "predictions.npz", conditions=np.asarray(conds, dtype=str),
                                states=np.stack(predictions), controls=ctx["ctrl_base"])
        deg20, rules = norman_deg20(test, conds, ctrl_mean, obs_gene)
        profiles = rows_from_profiles(
            "Norman2019", split, "K562", "scFlowBox", conds, pred_gene, obs_gene, ctrl_mean, ref, deg20,
            extra={"task": task_of, "n_true": counts, "deg20_rule": rules,
                   "n_genes": {c: len(targets(c)) for c in conds}},
        )
        ca = []
        for task, group in {"ALL": conds, **ctx["tasks"]}.items():
            if len(group) >= 2:
                ca.append(dict(split=split, task=task, n_conds=len(group),
                               ca_gene=centroid_accuracy(pred_gene, obs_gene, group)[0],
                               ca_pca=centroid_accuracy(pred_pc, obs_pc, group)[0]))
        return {"metrics": pd.DataFrame(rows), "systema": pd.DataFrame(profiles),
                "ca": pd.DataFrame(ca, columns=["split", "task", "n_conds", "ca_gene", "ca_pca"])}

    return evaluate
