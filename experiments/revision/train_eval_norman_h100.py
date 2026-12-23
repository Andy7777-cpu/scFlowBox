"""Shared training, prediction and metric primitives used by the revision experiments."""

import inspect
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr

# Support running the experiment files directly from a source checkout.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scflowbox.gf0415 import FlowBoxModel, FlowBoxTrainer, _get_model_params


TASKS = ["unseensingle", "comboseen0", "comboseen1", "comboseen2"]


def to_dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def filter_kwargs(cls_or_func, kwargs):
    sig = inspect.signature(cls_or_func)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def parse_condition(cond):
    cond = str(cond)
    if cond == "ctrl":
        return "ctrl", "ctrl"
    parts = cond.split("+")
    if len(parts) == 1:
        return parts[0], "ctrl"
    return parts[0], parts[1]


def build_train_gene_condition_encoder(ad_train, train_conditions):
    """Encode targets with training PCA loadings, target indicators and multiplicity flags."""
    gnames = ad_train.var["gene_name"].astype(str).values
    pcs = np.asarray(ad_train.varm["PCs"], dtype=np.float32)  # (n_genes, 50)
    g2idx = {g: i for i, g in enumerate(gnames)}
    pca_dim = pcs.shape[1]

    # Unit-normalize gene loading vectors (train-only)
    norms = np.linalg.norm(pcs, axis=1, keepdims=True) + 1e-8
    pcs_norm = (pcs / norms).astype(np.float32)
    zero_p = np.zeros((pca_dim,), dtype=np.float32)

    train_genes = sorted({
        g for c in train_conditions for g in parse_condition(c)
        if g != "ctrl"
    })
    tg2i = {g: i for i, g in enumerate(train_genes)}
    n_tg = len(train_genes)

    def enc_gene_load(g):
        if g == "ctrl" or g not in g2idx:
            return zero_p
        return pcs_norm[g2idx[g]]

    def transform(cond):
        g1, g2 = parse_condition(cond)
        e1 = enc_gene_load(g1)
        e2 = enc_gene_load(g2)
        is_double = float(g1 != "ctrl" and g2 != "ctrl")
        is_single = float((g1 != "ctrl") ^ (g2 != "ctrl"))
        e_sum = e1 + e2
        e_diff = np.abs(e1 - e2) * is_double
        oh = np.zeros((n_tg,), dtype=np.float32)
        if g1 in tg2i:
            oh[tg2i[g1]] += 1.0
        if g2 in tg2i:
            oh[tg2i[g2]] += 1.0
        flags = np.array([is_single, is_double], dtype=np.float32)
        return np.concatenate([e_sum, e_diff, oh, flags]).astype(np.float32)

    cond_dim = 2 * pca_dim + n_tg + 2
    return transform, cond_dim


def r2_mean(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    denom = np.sum((y_true - y_true.mean()) ** 2)
    if denom <= 1e-12:
        return np.nan
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def safe_pearson(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if min(a.size, b.size) < 2 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return np.nan
    return float(pearsonr(a, b)[0])


def subsample_rows(x, max_n=256, seed=0):
    x = np.asarray(x, dtype=np.float32)
    if x.shape[0] <= max_n:
        return x
    rng = np.random.default_rng(seed)
    idx = rng.choice(x.shape[0], size=max_n, replace=False)
    return x[idx]


def energy_distance_l2(x, y, max_n=256, seed=0):
    x = subsample_rows(x, max_n=max_n, seed=seed)
    y = subsample_rows(y, max_n=max_n, seed=seed + 1)
    dxy = cdist(x, y, metric="euclidean").mean()
    dxx = cdist(x, x, metric="euclidean").mean()
    dyy = cdist(y, y, metric="euclidean").mean()
    return float(2.0 * dxy - dxx - dyy)


def energy_distance_sq_exact(x, y):
    mx = np.asarray(x, dtype=np.float64).mean(axis=0)
    my = np.asarray(y, dtype=np.float64).mean(axis=0)
    return float(2.0 * np.sum((mx - my) ** 2))


def mmd_rbf(x, y, max_n=256, seed=0):
    x = subsample_rows(x, max_n=max_n, seed=seed)
    y = subsample_rows(y, max_n=max_n, seed=seed + 1)
    z = np.vstack([x, y])
    dz = cdist(z, z, metric="sqeuclidean")
    med = np.median(dz[dz > 0]) if np.any(dz > 0) else 1.0
    gamma = 1.0 / (2.0 * med + 1e-8)
    kxx = np.exp(-gamma * cdist(x, x, metric="sqeuclidean")).mean()
    kyy = np.exp(-gamma * cdist(y, y, metric="sqeuclidean")).mean()
    kxy = np.exp(-gamma * cdist(x, y, metric="sqeuclidean")).mean()
    return float(kxx + kyy - 2.0 * kxy)


def get_deg50_mask(ad_test, var_names, cond):
    """Match the archived top-50 gene list, with its original all-genes fallback."""
    if "rank_genes_groups_cov_all" in ad_test.uns:
        rg = ad_test.uns["rank_genes_groups_cov_all"]
        if isinstance(rg, dict) and cond in rg:
            genes = set(map(str, rg[cond][:50]))
            mask = np.array([v in genes for v in var_names], dtype=bool)
            if mask.sum() > 0:
                return mask
    return np.ones(len(var_names), dtype=bool)


def make_jit_predictor(trainer, n_steps=80):
    model = trainer.model
    params = _get_model_params(trainer)
    direction_max = jnp.asarray(trainer.current_direction_weight_max(), dtype=jnp.float32)
    dynamic_cap = jnp.asarray(float(trainer._dynamic_guidance_ratio_cap), dtype=jnp.float32)
    predict_rng = jax.random.PRNGKey(42)
    dt = jnp.asarray(1.0 / float(n_steps), dtype=jnp.float32)

    @jax.jit
    def _rollout(x_source, cond_vec):
        cond = jnp.broadcast_to(cond_vec[None, :], (x_source.shape[0], cond_vec.shape[-1]))

        def body(i, x):
            t = jnp.full((x.shape[0],), i * dt, dtype=jnp.float32)
            v = model.apply(
                {"params": params},
                x, t, cond,
                training=False,
                rngs={"dropout": predict_rng},
                direction_weight_max_override=direction_max,
                max_guidance_ratio_override=dynamic_cap,
            )
            return x + dt * v

        return jax.lax.fori_loop(0, n_steps, body, x_source)

    return _rollout
