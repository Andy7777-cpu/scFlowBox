"""Train and evaluate scFlowBox V9 for one SciPlex3 held-out drug split."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr
from sklearn.decomposition import PCA

from systema_official_lab import rows_from_profiles
from systema_official_metrics import centroid_accuracy, get_topk_de_gene_ids

CELL_LINES = ["A549", "K562", "MCF7"]
DOSES = [10.0, 100.0, 1000.0, 10000.0]


def to_dense_f32(x):
    if sparse.issparse(x):
        return x.toarray().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def build_condition_encoder(ecfp_dict, train_drugs, pca_dim=64):
    """Train-only PCA-64 on log1p(ECFP-1024) + dose & cell_line features (75-d total)."""
    tr_drugs = sorted(train_drugs)
    E_tr = np.stack([np.log1p(ecfp_dict[d]) for d in tr_drugs], axis=0).astype(np.float32)
    mu_e = E_tr.mean(axis=0, keepdims=True)
    sd_e = np.maximum(E_tr.std(axis=0, keepdims=True), 1e-6)
    n_comp = min(pca_dim, len(tr_drugs) - 1, E_tr.shape[1])
    pca_e = PCA(n_components=n_comp, random_state=0).fit((E_tr - mu_e) / sd_e)

    cl_to_idx = {cl: i for i, cl in enumerate(CELL_LINES)}
    dose_to_idx = {d: i for i, d in enumerate(DOSES)}

    def encode(cell_line, drug, dose_val):
        raw = np.log1p(ecfp_dict[drug]).astype(np.float32)[None, :]
        e_vec = pca_e.transform((raw - mu_e) / sd_e)[0].astype(np.float32)
        if len(e_vec) < pca_dim:
            e_vec = np.pad(e_vec, (0, pca_dim - len(e_vec)))
        # L2-normalize ECFP PCA embedding for stable conditioning
        e_vec = e_vec / (np.linalg.norm(e_vec) + 1e-6)

        ld = float(np.log10(max(float(dose_val), 1.0)) / 4.0)  # [0.25, 0.50, 0.75, 1.00]
        d_oh = np.zeros(4, dtype=np.float32)
        nearest_d = min(DOSES, key=lambda x: abs(x - float(dose_val)))
        d_oh[dose_to_idx[nearest_d]] = 1.0

        cl_oh = np.zeros(3, dtype=np.float32)
        cl_oh[cl_to_idx[cell_line]] = 1.0

        inter = cl_oh * ld
        return np.concatenate([e_vec, np.array([ld], dtype=np.float32), d_oh, cl_oh, inter], axis=0).astype(np.float32)

    return encode, pca_dim + 1 + 4 + 3 + 3  # 75


def train_sciplex(X_pca_tr, ctrl_idx_by_cl, cond_list, cond_cl_list, pert_by_cond, emb_by_cond, cond_dim, *,
                  total_steps=4000, seed=1, K_conds=8, cells_per_cond=32, learning_rate=5e-4,
                  weight_decay=1e-2, log_freq=1000):
    """Condition-balanced batches with separate vehicle pools for each cell line."""
    import flax
    import jax
    import jax.numpy as jnp
    import optax
    from train_eval_norman_h100 import FlowBoxModel, FlowBoxTrainer, filter_kwargs
    from train_step import make_multicond_jit_step

    schedule_steps = 4000  # Short runs use the same warmup as the full experiment.
    gene_dim = int(X_pca_tr.shape[1])
    model_kwargs = filter_kwargs(FlowBoxModel, dict(
        gene_dim=gene_dim,
        condition_dim=cond_dim,
        latent_dim=gene_dim,
        n_tokens=16,
        token_dim=32,
        num_flow_layers=4,
        num_potential_layers=3,
        num_heads=4,
        num_scales=3,
        enable_dissipation=True,
        gamma=0.1,
        cond_dropout_rate=0.0,
        dropout_rate=0.05,
        direction_weight_max=1.5,
        max_guidance_ratio=0.45,
    ))
    model = FlowBoxModel(**model_kwargs)
    trainer_kwargs = filter_kwargs(FlowBoxTrainer, dict(
        model=model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        ranking_margin=1.0,
        gamma=0.5,
        # These initializer values are retained for parameter compatibility.
        # Both optional training terms are disabled in make_multicond_jit_step.
        endpoint_alignment_weight=0.05,
        gate_reg_weight=0.015,
        rollout_steps_train=2,
        warmup_steps=max(200, schedule_steps // 4),
        ema_decay=0.99,
        seed=seed,
    ))
    trainer = FlowBoxTrainer(**trainer_kwargs)

    n_conds = len(cond_list)
    rng_np = np.random.default_rng(seed)

    def sample_k_batch():
        cis = rng_np.choice(n_conds, size=K_conds, replace=n_conds < K_conds)
        x0_list, x1_list, ce_list = [], [], []
        for ci in cis:
            ci = int(ci)
            cl = cond_cl_list[ci]
            c_pool = ctrl_idx_by_cl[cl]
            p_pool = pert_by_cond[ci]
            c_sel = rng_np.choice(c_pool, size=cells_per_cond, replace=len(c_pool) < cells_per_cond)
            p_sel = rng_np.choice(p_pool, size=cells_per_cond, replace=len(p_pool) < cells_per_cond)
            x0_list.append(X_pca_tr[c_sel])
            x1_list.append(X_pca_tr[p_sel])
            ce_list.append(np.repeat(emb_by_cond[ci][None, :], cells_per_cond, axis=0))
        return np.stack(x0_list, 0), np.stack(x1_list, 0), np.stack(ce_list, 0)

    sx0, _, sce = sample_k_batch()
    trainer.init_model(jnp.asarray(sx0[0]), jnp.asarray(sce[0]))

    lr_sched = optax.warmup_cosine_decay_schedule(
        init_value=learning_rate * 0.1,
        peak_value=learning_rate,
        warmup_steps=min(300, schedule_steps // 10),
        decay_steps=schedule_steps,
        end_value=learning_rate * 0.02,
    )
    flat_params = flax.traverse_util.flatten_dict(trainer._params)
    flat_labels = {}
    for path in flat_params.keys():
        path_str = "/".join(str(p) for p in path)
        if "aux/log_var" in path_str or "aux/raw_" in path_str:
            flat_labels[path] = "aux"
        elif "model/potential_net" in path_str or "model/grad_proj" in path_str:
            flat_labels[path] = "potential"
        elif "model/gate_net" in path_str:
            flat_labels[path] = "gate"
        elif "model/tokenizer" in path_str or "model/encoder_block" in path_str:
            flat_labels[path] = "encoder"
        else:
            flat_labels[path] = "default"
    label_tree = flax.core.freeze(flax.traverse_util.unflatten_dict(flat_labels))
    trainer._optimizer = optax.multi_transform(
        {
            "aux": optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr_sched)),
            "potential": optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(lambda s: lr_sched(s) * 1.8, weight_decay=weight_decay)),
            "gate": optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(lambda s: lr_sched(s) * 1.5, weight_decay=weight_decay)),
            "encoder": optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(lambda s: lr_sched(s) * 1.2, weight_decay=weight_decay)),
            "default": optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(lr_sched, weight_decay=weight_decay)),
        },
        label_tree,
    )
    trainer._opt_state = trainer._optimizer.init(trainer._params)

    ema_params = trainer._params
    ema_beta = jnp.asarray(0.995, dtype=jnp.float32)

    @jax.jit
    def update_ema(ep, p):
        return jax.tree_util.tree_map(lambda a, b: ema_beta * a + (1.0 - ema_beta) * b, ep, p)

    step_fn = make_multicond_jit_step(trainer, use_endpoint=False, use_gate_reg=False)

    t0 = time.perf_counter()
    for step in range(total_steps):
        x0_k, x1_k, ce_k = sample_k_batch()
        trainer._rng, step_rng, t_rng = jax.random.split(trainer._rng, 3)
        t_k = jax.random.uniform(t_rng, (K_conds, cells_per_cond), minval=0.0, maxval=1.0)
        aux_scale = jnp.asarray(trainer._compute_aux_scale(step), dtype=jnp.float32)
        dyn_cap = jnp.asarray(trainer._dynamic_guidance_ratio_cap, dtype=jnp.float32)

        trainer._params, trainer._opt_state, loss, aux, _ = step_fn(
            trainer._params, trainer._opt_state,
            jnp.asarray(x0_k), jnp.asarray(x1_k), t_k, jnp.asarray(ce_k),
            step_rng,
            jnp.asarray(trainer._ema_state.fm, dtype=jnp.float32),
            jnp.asarray(trainer._ema_state.diss, dtype=jnp.float32),
            jnp.asarray(trainer._ema_state.recon, dtype=jnp.float32),
            aux_scale, dyn_cap,
        )
        if step >= 300:
            ema_params = update_ema(ema_params, trainer._params)
        else:
            ema_params = trainer._params

        if step < 20 or (step % 10 == 0) or (step == total_steps - 1):
            aux_py = {k: float(np.asarray(v)) for k, v in aux.items()}
            d = trainer.ema_decay
            trainer._ema_state.fm = d * trainer._ema_state.fm + (1 - d) * aux_py["loss_fm"]
            trainer._ema_state.diss = d * trainer._ema_state.diss + (1 - d) * max(aux_py["loss_diss_raw"], 1e-8)
            trainer._ema_state.recon = d * trainer._ema_state.recon + (1 - d) * max(aux_py["loss_recon_raw"], 1e-8)
            trainer._update_dynamic_thresholds(aux_py)
        if step == 0 or (step + 1) % log_freq == 0 or step == total_steps - 1:
            jax.block_until_ready(loss)
            print(f"  [step {step + 1:5d}/{total_steps}] L={float(loss):.4f} FM={float(aux['loss_fm']):.4f} "
                  f"Pot={float(aux['loss_diss_raw']):.4f} "
                  f"lr={float(lr_sched(jnp.minimum(step, 10**9))):.2e} ({time.perf_counter() - t0:.1f}s)", flush=True)

    jax.block_until_ready(ema_params)
    trainer._params = ema_params
    return trainer


def load_data(data_dir, metadata):
    import anndata as ad

    meta = json.loads(metadata.read_text(encoding="utf-8-sig"))
    with np.load(data_dir / "drug_ecfp1024.npz", allow_pickle=False) as fingerprints:
        ecfp = {k: fingerprints[k].astype(np.float32) for k in fingerprints.files}
    for drug, values in ecfp.items():
        if values.shape != (1024,) or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"Expected a nonnegative 1,024-element fingerprint for {drug!r}.")
    D = {"meta": meta, "ecfp_dict": ecfp}
    adata = ad.read_h5ad(data_dir / "sciplex3_500genes_log1p.h5ad")
    D["X_all"] = to_dense_f32(adata.X)
    if D["X_all"].shape[1] < 100 or not np.isfinite(D["X_all"]).all():
        raise ValueError("Expression must contain at least 100 genes and finite values.")
    obs = adata.obs.reset_index(drop=True)
    del adata
    if obs[["cell_line", "control", "condition"]].isna().any().any():
        raise ValueError("Cell line, control flag and condition must be present for every cell.")
    if not obs.control.isin([True, False, 0, 1]).all():
        raise ValueError("Use boolean or numeric 0/1 values for obs.control.")
    if not obs.cell_line.isin(CELL_LINES).all():
        raise ValueError(f"Unexpected cell line. Expected {CELL_LINES}.")
    treated = obs.loc[~obs.control.astype(bool)]
    doses = treated.dose_val.astype(float)
    if treated.drug.isna().any() or not np.isfinite(doses).all() or (doses < 0).any():
        raise ValueError("Each treated cell needs a drug ID and finite nonnegative dose.")
    drugs = set(treated.drug.astype(str))
    if drugs != set(ecfp):
        raise ValueError(f"Mismatch between drug IDs and fingerprint keys: {sorted(drugs ^ set(ecfp))}")
    unique = obs.groupby("condition", observed=True)[["cell_line", "drug", "dose_val", "control"]]
    if (unique.nunique(dropna=False) > 1).any().any():
        raise ValueError("Each condition must identify a unique cell line, drug, dose and control flag.")
    cl_arr = obs["cell_line"].astype(str).values
    drug_arr = obs["drug"].astype(str).values
    dose_arr = obs["dose_val"].astype(np.float32).values
    ctrl_arr = obs["control"].astype(bool).values
    cond_arr = obs["condition"].astype(str).values
    cond_to_idx = {}
    for idx, c in enumerate(cond_arr):
        cond_to_idx.setdefault(c, []).append(idx)
    cond_to_idx = {k: np.asarray(v, dtype=np.int64) for k, v in cond_to_idx.items()}
    cond_meta = {}
    for c, idxs in cond_to_idx.items():
        i0 = idxs[0]
        cond_meta[c] = (cl_arr[i0], drug_arr[i0], float(dose_arr[i0]), bool(ctrl_arr[i0]))
    D["cond_to_idx"], D["cond_meta"] = cond_to_idx, cond_meta
    D["cl_arr"], D["ctrl_arr"] = cl_arr, ctrl_arr
    print(f"  X_all={D['X_all'].shape}, n_conds={len(cond_to_idx)}", flush=True)
    return D


def build_context(D, split_id):
    meta, ecfp_dict, X_all = D["meta"], D["ecfp_dict"], D["X_all"]
    cond_to_idx, cond_meta = D["cond_to_idx"], D["cond_meta"]
    ood_drugs = set(meta["splits"][str(split_id)]["ood_drugs"])
    if not ood_drugs or not ood_drugs <= set(ecfp_dict):
        raise ValueError("Held-out drugs must be a non-empty subset of fingerprint keys.")
    train_drugs = sorted(set(ecfp_dict) - ood_drugs)
    if len(train_drugs) < 2:
        raise ValueError("Fingerprint PCA requires at least two training drugs.")

    # 200 Vehicle control cells per cell line strictly for the evaluation rollout (zero overlap with train controls)
    rng_split = np.random.default_rng(100 + split_id)
    eval_ctrl_idx_by_cl, train_ctrl_idx_by_cl = {}, {}
    cl_arr, ctrl_arr = D["cl_arr"], D["ctrl_arr"]
    for cl in CELL_LINES:
        c_all = np.where((cl_arr == cl) & ctrl_arr)[0]
        if len(c_all) <= 200:
            raise ValueError(f"Need 200 reserved controls and training controls for {cl}.")
        perm = rng_split.permutation(c_all)
        eval_ctrl_idx_by_cl[cl] = perm[:200]
        train_ctrl_idx_by_cl[cl] = perm[200:]

    tr_conds, ood_conds = [], []
    for c, (cl, dr, dv, is_c) in sorted(cond_meta.items()):
        if is_c:
            continue
        if dr in ood_drugs:
            ood_conds.append(c)
        elif dr in ecfp_dict:
            tr_conds.append(c)
    print(f"  Split {split_id}: train_drugs={len(train_drugs)} ({len(tr_conds)} conds), ood_drugs={len(ood_drugs)} "
          f"({len(ood_conds)} conds)", flush=True)

    if {cond_meta[c][0] for c in tr_conds} != set(CELL_LINES):
        raise ValueError("Each cell line needs at least one treated training condition.")

    # Fit PCA-100 using at most 80,000 training cells.
    tr_cell_indices = np.concatenate(
        [train_ctrl_idx_by_cl[cl] for cl in CELL_LINES] + [cond_to_idx[c] for c in tr_conds]
    )
    if len(tr_cell_indices) < 100:
        raise ValueError("PCA-100 requires at least 100 training cells.")
    pca_fit_idx = rng_split.choice(tr_cell_indices, size=min(80000, len(tr_cell_indices)), replace=False)
    t_pca = time.perf_counter()
    pca100 = PCA(n_components=100, random_state=split_id).fit(X_all[pca_fit_idx])
    pcs = pca100.components_.T.astype(np.float32)
    x_mean = pca100.mean_.astype(np.float32)
    print(f"  Train-only PCA-100 fit in {time.perf_counter() - t_pca:.1f}s "
          f"(explained variance={100 * float(pca100.explained_variance_ratio_.sum()):.1f}%)", flush=True)
    Z_all = ((X_all - x_mean) @ pcs).astype(np.float32)

    cond_enc, cond_dim = build_condition_encoder(ecfp_dict, train_drugs, pca_dim=64)

    pert_by_cond_list, cond_cl_list, emb_list = [], [], []
    tr_pert_x_by_cl = {cl: [] for cl in CELL_LINES}
    for c in tr_conds:
        cl, dr, dv, _ = cond_meta[c]
        tr_pert_x_by_cl[cl].append(X_all[cond_to_idx[c]].mean(0))
        pert_by_cond_list.append(cond_to_idx[c])
        cond_cl_list.append(cl)
        emb_list.append(cond_enc(cl, dr, dv))
    return dict(
        split=split_id, train_drugs=train_drugs, tr_conds=tr_conds, ood_conds=ood_conds,
        eval_ctrl_idx_by_cl=eval_ctrl_idx_by_cl, train_ctrl_idx_by_cl=train_ctrl_idx_by_cl,
        pcs=pcs, x_mean=x_mean, Z_all=Z_all, cond_enc=cond_enc, cond_dim=cond_dim,
        pert_by_cond_list=pert_by_cond_list, cond_cl_list=cond_cl_list,
        emb_by_cond=np.stack(emb_list, 0).astype(np.float32),
        # Use the original precision for distribution (float32) and profile (float64) metrics.
        ctrl_mu_x_cl32={cl: X_all[train_ctrl_idx_by_cl[cl]].mean(0) for cl in CELL_LINES},
        pert_ref_x_cl32={cl: np.mean(tr_pert_x_by_cl[cl], axis=0).astype(np.float32) for cl in CELL_LINES},
        ctrl_mu_x_cl={cl: X_all[train_ctrl_idx_by_cl[cl]].mean(0).astype(np.float64) for cl in CELL_LINES},
        pert_ref_x_cl={cl: np.mean(tr_pert_x_by_cl[cl], axis=0).astype(np.float64) for cl in CELL_LINES},
    )


# ----------------------------------------------------------------------------------------------
# test-set evaluation: the paper's SciPlex3 evaluator + official Systema metrics + CA
# ----------------------------------------------------------------------------------------------
def make_test_evaluator(D, ctx, limit=0):
    import jax.numpy as jnp
    from train_eval_norman_h100 import (
        energy_distance_l2, energy_distance_sq_exact, make_jit_predictor,
        mmd_rbf, r2_mean, safe_pearson,
    )

    split_id = ctx["split"]
    X_all, Z_all, pcs, x_mean = D["X_all"], ctx["Z_all"], ctx["pcs"], ctx["x_mean"]
    cond_to_idx, cond_meta, cond_enc = D["cond_to_idx"], D["cond_meta"], ctx["cond_enc"]
    ood_conds = ctx["ood_conds"]
    scored = ood_conds[:limit] if limit else ood_conds
    pos = {c: i for i, c in enumerate(ood_conds)}
    true_cells = {c: X_all[cond_to_idx[c]] for c in scored}
    true_z = {c: Z_all[cond_to_idx[c]] for c in scored}
    true_x = {c: true_cells[c].mean(0) for c in scored}
    true_pca = {c: true_z[c].mean(0) for c in scored}
    cl_of = {c: cond_meta[c][0] for c in scored}
    drug_of = {c: cond_meta[c][1] for c in scored}
    dose_of = {c: cond_meta[c][2] for c in scored}
    n_true = {c: int(len(cond_to_idx[c])) for c in scored}
    ctrl_mu_x_cl, pert_ref_x_cl = ctx["ctrl_mu_x_cl"], ctx["pert_ref_x_cl"]
    deg20 = {c: get_topk_de_gene_ids(ctrl_mu_x_cl[cl_of[c]], true_x[c], k=20) for c in scored}
    eval_ctrl_pca_cl = {cl: Z_all[ctx["eval_ctrl_idx_by_cl"][cl]] for cl in CELL_LINES}
    eval_ctrl_j_cl = {cl: jnp.asarray(eval_ctrl_pca_cl[cl], dtype=jnp.float32) for cl in CELL_LINES}

    def evaluate(tr):
        rollout = make_jit_predictor(tr, n_steps=80)
        conv_rows, pred_x, pred_pca = [], {}, {}
        for c in scored:
            i = pos[c]
            cl, dr, dv, _ = cond_meta[c]
            idxs = cond_to_idx[c]
            true_mu_x = true_x[c]
            ctrl_mu_x = ctx["ctrl_mu_x_cl32"][cl]
            pert_ref_x = ctx["pert_ref_x_cl32"][cl]
            deg50_idx = np.argsort(np.abs(true_mu_x - ctrl_mu_x))[-50:]
            ce = cond_enc(cl, dr, dv)

            pz = np.asarray(rollout(eval_ctrl_j_cl[cl], jnp.asarray(ce, dtype=jnp.float32)), dtype=np.float32)
            px = (pz @ pcs.T + x_mean).astype(np.float32)
            pmu_x = px.mean(0)
            sp = pz.std(0)
            st_true = true_z[c].std(0)
            cov_true = np.cov(true_z[c].T) if len(idxs) > 1 else None
            std_mae = float(np.mean(np.abs(st_true - sp)))
            std_r = float(pearsonr(st_true, sp)[0]) if (np.std(st_true) > 1e-8 and np.std(sp) > 1e-8) else np.nan
            cov_frob = (float(np.linalg.norm(cov_true - np.cov(pz.T), ord="fro"))
                        if cov_true is not None else np.nan)
            conv_rows.append({
                "method": "scFlowBox",
                "split": split_id,
                "cell_line": cl,
                "drug": dr,
                "dose": dv,
                "condition": c,
                "n_true": int(len(idxs)),
                "encoded_e_dist_sq": energy_distance_sq_exact(true_z[c], pz),
                "encoded_e_dist_l2": energy_distance_l2(true_z[c], pz, max_n=200, seed=split_id * 1000 + i),
                "encoded_mmd": mmd_rbf(true_z[c], pz, max_n=200, seed=split_id * 1000 + i),
                "decoded_r2": r2_mean(true_mu_x, pmu_x),
                "decoded_e_dist_l2": energy_distance_l2(true_cells[c], px, max_n=160, seed=split_id * 1000 + i),
                "deg50_e_dist_l2": energy_distance_l2(true_cells[c][:, deg50_idx], px[:, deg50_idx], max_n=200, seed=split_id * 1000 + i),
                "r_ctrl_all": safe_pearson(true_mu_x - ctrl_mu_x, pmu_x - ctrl_mu_x),
                "sys_r_all": safe_pearson(true_mu_x - pert_ref_x, pmu_x - pert_ref_x),
                "r_ctrl_deg50": safe_pearson((true_mu_x - ctrl_mu_x)[deg50_idx], (pmu_x - ctrl_mu_x)[deg50_idx]),
                "sys_r_deg50": safe_pearson((true_mu_x - pert_ref_x)[deg50_idx], (pmu_x - pert_ref_x)[deg50_idx]),
                "pca_std_mae": std_mae,
                "pca_std_r": std_r,
                "pca_cov_frob": cov_frob,
            })
            pred_pca[c] = pz.mean(0)
            pred_x[c] = pmu_x
        conds = list(pred_x)
        off = pd.DataFrame(rows_from_profiles(
            "SciPlex3", split_id, cl_of, "scFlowBox", conds, pred_x, true_x, ctrl_mu_x_cl, pert_ref_x_cl, deg20,
            extra={"drug": drug_of, "dose": dose_of, "n_true": n_true}))
        ca_rows = []
        for cl in CELL_LINES:
            cl_conds = [c for c in conds if cl_of[c] == cl]
            if len(cl_conds) < 2:
                continue
            ca_rows.append({"dataset": "SciPlex3", "split": split_id, "task": "ALL", "cell_line": cl,
                            "method": "scFlowBox", "n_conds": len(cl_conds),
                            "ca_gene": centroid_accuracy(pred_x, true_x, cl_conds)[0],
                            "ca_pca": centroid_accuracy(pred_pca, true_pca, cl_conds)[0]})
        columns = ["dataset", "split", "task", "cell_line", "method", "n_conds", "ca_gene", "ca_pca"]
        return dict(conv=pd.DataFrame(conv_rows), official=off, ca=pd.DataFrame(ca_rows, columns=columns))

    return evaluate


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, help="Optional path to the split JSON")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check-data", action="store_true", help="Validate the split and preprocessing without training")
    parser.add_argument("--split", type=int, required=True, choices=range(6, 11))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--steps", type=int, default=4000, help="Stop after this many of the 4000 updates")
    parser.add_argument("--limit", type=int, default=0, help="Score only the first N conditions for a smoke test")
    args = parser.parse_args(argv)
    if not args.check_data and args.output_dir is None:
        parser.error("--output-dir is required for training")
    if args.limit < 0 or not 1 <= args.steps <= 4000:
        parser.error("Use --limit >= 0 and --steps between 1 and 4000.")
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Seeds must be distinct unsigned 32-bit integers.")
    return args


def main(argv=None):
    args = parse_args(argv)
    metadata = args.metadata or args.data_dir / "sciplex_splits6_10_meta.json"
    data = load_data(args.data_dir, metadata)
    ctx = build_context(data, args.split)
    if args.check_data:
        print(f"Validated split {args.split}, condition dimension {ctx['cond_dim']}.")
        return
    import jax

    evaluate = make_test_evaluator(data, ctx, args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("JAX devices:", jax.devices(), flush=True)
    for seed in args.seeds:
        tag = f"s{seed}_sched4000_split{args.split}_step{args.steps}"
        if args.limit:
            tag += f"_smoke{args.limit}"
        print("Training", tag, flush=True)
        trainer = train_sciplex(
            ctx["Z_all"], ctx["train_ctrl_idx_by_cl"], ctx["tr_conds"], ctx["cond_cl_list"],
            ctx["pert_by_cond_list"], ctx["emb_by_cond"], ctx["cond_dim"],
            total_steps=args.steps, seed=seed,
        )
        for name, table in evaluate(trainer).items():
            path = args.output_dir / f"{name}_{tag}.csv"
            table.assign(seed=seed, schedule_steps=4000, step=args.steps).to_csv(path, index=False)
            print(f"Saved {len(table)} rows to {path}", flush=True)


if __name__ == "__main__":
    main()
