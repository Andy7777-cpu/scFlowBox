# -*- coding: utf-8 -*-

# ===== 必须放在所有 import jax 之前 =====
import os


def _sanitize_thread_env():
    val = os.environ.get('OMP_NUM_THREADS', '').strip()
    if not val.isdigit() or int(val) <= 0:
        os.environ['OMP_NUM_THREADS'] = '8'


_sanitize_thread_env()
import gc
import traceback
import re
import json
import math
import time as time_module
import argparse
import warnings
import pickle
import hashlib
import inspect
import sys

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")


def _patch_numpy_asarray_copy():
    try:
        np.asarray([1], copy=False)
        return
    except (TypeError, ValueError):
        pass

    _old_asarray = np.asarray
    _old_array = np.array

    def _asarray_compat(a, dtype=None, order=None, *, like=None, copy=None):
        kwargs = {}
        if dtype is not None:
            kwargs["dtype"] = dtype
        if order is not None:
            kwargs["order"] = order
        if like is not None:
            kwargs["like"] = like
        if copy is True:
            return _old_array(a, copy=True, **kwargs)
        return _old_asarray(a, **kwargs)

    np.asarray = _asarray_compat


_patch_numpy_asarray_copy()
warnings.filterwarnings("ignore", category=FutureWarning)


def _normalize_runtime_path(path):
    if path is None:
        return path
    path = str(path).strip().strip('"').strip("'")
    if os.name != 'nt':
        m = re.match(r'^([A-Za-z]):[\/](.*)$', path)
        if m:
            drive = m.group(1).lower()
            rest = m.group(2).replace('\\', '/')
            return f'/mnt/{drive}/{rest}'
    return path


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr, ttest_ind
from scipy.io import savemat

import pandas as pd
import scipy.sparse as sp
import anndata as ad
import scanpy as sc

import jax
import jax.numpy as jnp
import optax
import flax.linen as nn

# ==========================================
# 参数解析
# ==========================================
parser = argparse.ArgumentParser(description="FlowBox 全量训练（条件特异评估修正版）")
parser.add_argument("--epochs", type=int, default=10000, help="训练迭代次数")
parser.add_argument(
    "--mode",
    type=str,
    default="train_only",
    choices=["train_only", "quick", "full", "ablation_only", "viz_only"],
    help="运行模式",
)
parser.add_argument("--use_condition_sampler_train_only", action="store_true", help="train_only 模式下也启用 condition-aware sampler（默认关闭以提速）")
parser.add_argument("--gamma", type=float, default=0.5, help="兼容旧接口保留")
parser.add_argument("--margin", type=float, default=1.0, help="对比分离边距 ξ")
parser.add_argument("--batch_size", type=int, default=8, help="批次大小")
parser.add_argument("--latent_dim", type=int, default=16, help="潜在空间维度 / condition dim")
parser.add_argument("--n_tokens", type=int, default=16, help="token/module latent 数量")
parser.add_argument("--token_dim", type=int, default=16, help="每个 token 的维度")
parser.add_argument("--num_flow_layers", type=int, default=4, help="多尺度条件流主干层数")
parser.add_argument("--num_potential_layers", type=int, default=3, help="势场分支层数")
parser.add_argument("--num_heads", type=int, default=4, help="token mixer 注意力头数")
parser.add_argument("--num_scales", type=int, default=3, help="multi-scale flow heads 数量")
parser.add_argument("--endpoint_alignment_weight", type=float, default=0.35, help="可学习 endpoint alignment 权重的初始值")
parser.add_argument("--gate_reg_weight", type=float, default=0.015, help="可学习 gate regularization 权重的初始值")
parser.add_argument("--max_guidance_ratio", type=float, default=0.45, help="动态 guidance ratio cap 的初始值")
parser.add_argument("--rollout_steps_train", type=int, default=2, help="训练时 endpoint alignment rollout 步数")
parser.add_argument("--cond_dropout_rate", type=float, default=0.05, help="condition dropout rate")
parser.add_argument("--n_ablation_repeats", type=int, default=5, help="消融实验重复次数")
parser.add_argument("--save_dir", type=str, default="./flowbox_results", help="保存目录")
parser.add_argument(
    "--data_path",
    type=str,
    default="data/zebrafish_processed.h5ad",
    help="H5AD数据路径",
)
parser.add_argument("--use_cellflow", action="store_true", help="同时运行 CellFlow 基线")
parser.add_argument("--cellflow_epochs", type=int, default=10, help="CellFlow 基线训练迭代次数")
parser.add_argument("--n_sample", type=int, default=0, help="数据采样量, 0=全部")
parser.add_argument("--cache_dir", type=str, default="./npy_cache_full", help="缓存目录")
parser.add_argument("--no_cache", action="store_true", help="不使用磁盘缓存")
parser.add_argument(
    "--test_condition",
    type=str,
    default="<auto>",
    help="held-out 测试条件，<auto> 表示自动选择",
)
parser.add_argument("--warmup_steps", type=int, default=2800, help="自适应课程释放的参考步数")
parser.add_argument("--ema_decay", type=float, default=0.99, help="EMA 衰减")
parser.add_argument("--direction_weight_max", type=float, default=1.50, help="可学习 direction-weight 上界的初始值")
parser.add_argument("--log_freq", type=int, default=1, help="日志打印间隔")
parser.add_argument("--eval_steps", type=int, default=100, help="预测积分步数")
parser.add_argument("--n_eval", type=int, default=512, help="每个 condition 的评估细胞数")
parser.add_argument("--early_stop_eval_freq", type=int, default=500, help="每隔多少训练步做一次 held-out 评估")
parser.add_argument("--early_stop_patience", type=int, default=8, help="连续多少次评估无提升则早停")
parser.add_argument("--early_stop_min_delta", type=float, default=1e-4, help="判定提升所需的最小改变量")
parser.add_argument("--early_stop_metric", type=str, default="e_dist", choices=["rmse", "mse", "mae", "r2", "pearson_r", "spearman_r", "pca_dist", "mmd", "e_dist"], help="held-out 早停监控指标")
parser.add_argument("--disable_early_stop", action="store_true", help="关闭早停，仅按总迭代数训练")
parser.add_argument("--ablation_log_freq", type=int, default=3000, help="消融实验日志频率")
parser.add_argument("--transition_n_cells", type=int, default=64, help="转折基因程序分析使用的细胞数")
parser.add_argument("--transition_n_steps", type=int, default=40, help="转折基因程序分析 rollout 步数")
parser.add_argument("--transition_top_k", type=int, default=30, help="转折基因程序分析 top genes 数量")
parser.add_argument("--transition_window_radius", type=int, default=3, help="转折窗口半径（step）")
parser.add_argument("--transition_enrich_top_n", type=int, default=24, help="用于 guidance-specific 富集分析的候选基因数（建议 20-30）")
parser.add_argument("--transition_enrich_organism", type=str, default="fish", help="外部富集分析物种标识（如 fish / human / mouse）")
parser.add_argument("--transition_enrich_gene_sets", type=str, default="GO_Biological_Process_2023,GO_Molecular_Function_2023,GO_Cellular_Component_2023", help="逗号分隔的富集库名称")
parser.add_argument("--transition_timecourse_top_n", type=int, default=9, help="绘制 ON/OFF 时间序列对照的 guidance-specific 基因数")
parser.add_argument("--transition_repeat_subsets", type=int, default=5, help="重复稳定性分析的随机子集次数（不重训）")
parser.add_argument("--transition_repeat_cells", type=int, default=48, help="每次重复稳定性分析使用的细胞数，0 表示自动")
parser.add_argument("--skip_transition_analysis", action="store_true", help="跳过转折基因程序分析")
parser.add_argument("--transition_full_outputs", action="store_true", help="启用完整的转折分析输出（外部富集与重复稳定性）")
parser.add_argument("--trajectory_embed_method", type=str, default="spectral", choices=["spectral", "diffmap", "pca", "umap", "phate"], help="轨迹分解可视化嵌入方法")
parser.add_argument("--trajectory_projection_dims", type=int, default=3, choices=[2, 3], help="轨迹分解可视化维度")
parser.add_argument("--trajectory_max_background", type=int, default=1200, help="轨迹分解背景点上限")
args, _unknown = parser.parse_known_args()
args.data_path = _normalize_runtime_path(args.data_path)
args.save_dir = _normalize_runtime_path(args.save_dir)
args.cache_dir = _normalize_runtime_path(args.cache_dir)

CURRENT_EPOCHS = args.epochs
MODE = args.mode
SAVE_DIR = args.save_dir
CACHE_DIR = args.cache_dir
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

X_NPY_PATH = os.path.join(CACHE_DIR, "X_aligned.npy")
OBS_PKL_PATH = os.path.join(CACHE_DIR, "obs.pkl")
VAR_PKL_PATH = os.path.join(CACHE_DIR, "var.pkl")
UNS_PKL_PATH = os.path.join(CACHE_DIR, "uns.pkl")

print("=" * 70)
print("FlowBox 全量训练（条件特异评估修正版）")
print(f"JAX devices: {jax.devices()}")
print(f"JAX backend: {jax.default_backend()}")
print(f"Data: {args.data_path}")
print(f"Mode: {MODE}")
print(f"Epochs: {CURRENT_EPOCHS}")
print(f"Batch size: {args.batch_size}")
print(f"Condition dim: {args.latent_dim}")
print(f"Curriculum ref steps: {args.warmup_steps}, EMA decay: {args.ema_decay}")
print(f"Direction weight max init: {args.direction_weight_max}")
print(f"Dynamic guidance ratio init: {args.max_guidance_ratio}")
print(f"Test condition: {args.test_condition}")
print(f"log_freq: {args.log_freq}")
print(f"eval_steps: {args.eval_steps}, n_eval: {args.n_eval}")
print("=" * 70)

# ==========================================
# 导入 guided_flow
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

import gf0415 as gf
from gf0415 import (
    GuidedCellFlow,
    FlowBoxModel,
    FlowBoxTrainer,
    check_gradient_flow,
    plot_field_potential_2d,
    plot_3d_potential_landscape,
    plot_perturbation_animation,
    plot_architecture_diagram,
    plot_training_dynamics,
    plot_batch_consistency,
    plot_cell_fate_bifurcation,
    plot_on_off_trajectory_compare_annotated,
    analyze_transition_gene_program,
    CELLFLOW_AVAILABLE as GUIDED_CELLFLOW_AVAILABLE,
)

try:
    import cellflow
    CELLFLOW_AVAILABLE = True
except ImportError:
    CELLFLOW_AVAILABLE = False
    print("CellFlow not installed, using standalone FlowBox mode")


def log(msg):
    timestamp = time_module.strftime("%H:%M:%S")
    print(f"[{timestamp}] {msg}", flush=True)


def _get_plot_model_params(trainer):
    """
    统一交给 adaptive guided_flow 中的 helper 处理，
    自动兼容 learnable direction max 与动态 guidance cap。
    """
    return gf._prepare_plot_params(trainer)


# ==========================================
# 通用小工具
# ==========================================
def _to_scalar(x):
    arr = np.asarray(x)
    return float(arr.reshape(-1)[0])


def _subsample(arr, max_n, seed=42):
    if len(arr) <= max_n:
        return arr
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(arr), max_n, replace=False)
    idx.sort()
    return arr[idx]


def _filter_supported_kwargs(callable_obj, kwargs):
    sig = inspect.signature(callable_obj)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _make_model(**kwargs):
    return FlowBoxModel(**_filter_supported_kwargs(FlowBoxModel, kwargs))


def _make_trainer(model, **kwargs):
    filtered = _filter_supported_kwargs(FlowBoxTrainer, kwargs)
    return FlowBoxTrainer(model=model, **filtered)


def _trainer_train(trainer, **kwargs):
    filtered = _filter_supported_kwargs(trainer.train, kwargs)
    return trainer.train(**filtered)


# ==========================================
# 数据加载 / 缓存
# ==========================================
def load_h5ad(file_path, n_sample=0):
    log(f"Loading: {file_path}")
    file_size_gb = os.path.getsize(file_path) / (1024 ** 3)
    log(f"  File size: {file_size_gb:.2f} GB")

    if n_sample > 0:
        adata_backed = sc.read(file_path, backed="r")
        n_total = adata_backed.n_obs
        log(f"  Total cells in file: {n_total:,}")
        if n_total > n_sample:
            rng = np.random.RandomState(42)
            indices = rng.choice(n_total, n_sample, replace=False)
            indices.sort()
            log(f"  Sampling {n_sample:,} cells...")
            adata = adata_backed[indices].to_memory()
        else:
            adata = adata_backed.to_memory()
    else:
        log("  Loading FULL dataset into memory...")
        t0 = time_module.time()
        adata = sc.read(file_path)
        log(f"  Loaded {adata.n_obs:,} cells × {adata.n_vars:,} genes in {time_module.time() - t0:.1f}s")

    if "X_aligned" in adata.obsm:
        mem_gb = adata.obsm["X_aligned"].nbytes / (1024 ** 3)
        log(f"  X_aligned memory: {mem_gb:.2f} GB")

    return adata


def save_cache(adata):
    log("Saving cache...")
    t0 = time_module.time()

    if "X_aligned" in adata.obsm:
        X = adata.obsm["X_aligned"]
    else:
        X = adata.X
        if hasattr(X, "toarray"):
            X = X.toarray()

    X = np.asarray(X, dtype=np.float32, order="C")
    np.save(X_NPY_PATH, X, allow_pickle=False)

    with open(OBS_PKL_PATH, "wb") as f:
        pickle.dump(adata.obs, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(VAR_PKL_PATH, "wb") as f:
        var_payload = {
            'var_names': adata.var_names.to_list(),
            'var': adata.var.copy(),
        }
        pickle.dump(var_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(UNS_PKL_PATH, "wb") as f:
        pickle.dump(adata.uns, f, protocol=pickle.HIGHEST_PROTOCOL)

    log(f"  Cache saved in {time_module.time() - t0:.1f}s")


def load_from_cache():
    log("Loading from cache (mmap)...")
    t0 = time_module.time()

    x_aligned = np.load(X_NPY_PATH, mmap_mode="r", allow_pickle=False)

    with open(OBS_PKL_PATH, "rb") as f:
        obs = pickle.load(f)
    with open(VAR_PKL_PATH, "rb") as f:
        var_payload = pickle.load(f)
    with open(UNS_PKL_PATH, "rb") as f:
        uns = pickle.load(f)

    if isinstance(var_payload, dict):
        var_names = list(var_payload.get('var_names', []))
        var = var_payload.get('var', None)
    elif isinstance(var_payload, pd.DataFrame):
        var = var_payload.copy()
        var_names = var.index.astype(str).tolist()
    else:
        var_names = list(var_payload)
        var = None

    n_obs = x_aligned.shape[0]
    n_genes = len(var_names)

    X_dummy = sp.csr_matrix((n_obs, n_genes), dtype=np.float32)
    if var is None or len(var.index) != n_genes:
        var = pd.DataFrame(index=pd.Index(var_names, name=None))
    else:
        var = var.copy()
        var.index = pd.Index(var.index.astype(str), name=None)

    adata = ad.AnnData(X=X_dummy, obs=obs, var=var)
    adata.obsm["X_aligned"] = x_aligned
    adata.uns = uns

    log(f"  Loaded {n_obs:,} cells from cache in {time_module.time() - t0:.1f}s")
    return adata


def _is_placeholder_gene_name_local(name):
    gene = str(name).strip().lower()
    if gene in {"", "nan", "none"}:
        return True
    return any(
        re.match(p, gene) for p in [
            r'^gene[_-]?\d+$', r'^feature[_-]?\d+$', r'^var[_-]?\d+$',
            r'^dim[_-]?\d+$', r'^latent[_-]?\d+$', r'^x\d+$', r'^g\d+$'
        ]
    )


def _prepare_gene_name_array(values):
    arr = np.asarray(values, dtype=object).astype(str).reshape(-1)
    cleaned = []
    for i, v in enumerate(arr):
        s = str(v).strip()
        cleaned.append(s if s else f'gene_{i}')
    return np.asarray(cleaned, dtype=object)


def _is_ensembl_like_name(name):
    s = str(name).strip().lower()
    return bool(re.match(r'^(ensdarg|ensdan|ens\w{0,8}g)\d+', s))


def _candidate_symbol_score(arr, source_name=''):
    arr = _prepare_gene_name_array(arr)
    if arr.size == 0:
        return -1e9
    lower = np.asarray([str(x).strip().lower() for x in arr], dtype=object)
    placeholder_frac = float(np.mean([_is_placeholder_gene_name_local(x) for x in lower]))
    ensembl_frac = float(np.mean([_is_ensembl_like_name(x) for x in lower]))
    unique_frac = float(len(set(lower.tolist())) / max(1, len(lower)))

    preferred_tokens = {
        'gene_symbol', 'genesymbol', 'symbol', 'gene_name', 'genename',
        'gene_short_name', 'short_name', 'feature_name', 'feature_names',
        'display_name', 'external_gene_name', 'name'
    }
    source_bonus = 0.0
    src = str(source_name).lower()
    if any(tok in src for tok in preferred_tokens):
        source_bonus += 2.0
    if 'var_names' in src:
        source_bonus += 0.1

    family_like_prefixes = (
        'wnt', 'fgf', 'hox', 'cdx', 'tbx', 'sox', 'pax', 'fox', 'gata',
        'bmp', 'shh', 'her', 'dlx', 'msx', 'notch', 'hand'
    )
    family_like_frac = float(np.mean([str(x).strip().lower().startswith(family_like_prefixes) for x in lower]))

    score = (
        4.0 * unique_frac
        - 6.0 * placeholder_frac
        - 5.0 * ensembl_frac
        + 3.0 * family_like_frac
        + source_bonus
    )
    return score


def resolve_gene_names_from_adata(adata, gene_dim):
    candidates = []

    if hasattr(adata, 'var_names') and len(adata.var_names) > 0:
        candidates.append(('var_names', _prepare_gene_name_array(np.asarray(adata.var_names))))

    if hasattr(adata, 'var') and isinstance(adata.var, pd.DataFrame):
        preferred_cols = [
            'gene_symbol', 'symbol', 'gene_name', 'gene_short_name',
            'external_gene_name', 'feature_name', 'name'
        ]
        cols = list(adata.var.columns)
        ordered_cols = [c for c in preferred_cols if c in cols] + [c for c in cols if c not in preferred_cols]
        for col in ordered_cols:
            series = adata.var[col]
            dtype_str = str(series.dtype).lower()
            is_text_like = (
                series.dtype == object
                or dtype_str.startswith('string')
                or dtype_str == 'category'
                or pd.api.types.is_categorical_dtype(series.dtype)
            )
            if is_text_like:
                try:
                    vals = _prepare_gene_name_array(series.astype(str).to_numpy())
                except Exception:
                    vals = _prepare_gene_name_array(series.to_numpy())
                candidates.append((f'var[{col}]', vals))

    if hasattr(adata, 'uns') and isinstance(adata.uns, dict):
        for key in [
            'aligned_var_names', 'aligned_gene_names', 'X_aligned_gene_names',
            'feature_names', 'gene_names', 'hvg_genes', 'var_names'
        ]:
            if key in adata.uns:
                try:
                    vals = _prepare_gene_name_array(adata.uns[key])
                    candidates.append((f'uns[{key}]', vals))
                except Exception:
                    pass

    seen = set()
    unique_candidates = []
    for name, arr in candidates:
        key = (name, arr.shape[0])
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append((name, arr))

    scored = []
    for name, arr in unique_candidates:
        if len(arr) == gene_dim:
            scored.append((_candidate_symbol_score(arr, name), name, arr))
    if scored:
        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_name, best_arr = scored[0]
        return best_arr, f'{best_name} (score={best_score:.2f})'

    scored = []
    for name, arr in unique_candidates:
        if len(arr) >= gene_dim:
            scored.append((_candidate_symbol_score(arr[:gene_dim], name), name, arr[:gene_dim]))
    if scored:
        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_name, best_arr = scored[0]
        return best_arr, f'{best_name}[:{gene_dim}] (score={best_score:.2f})'

    for name, arr in unique_candidates:
        if len(arr) > 0:
            if len(arr) >= gene_dim:
                out = arr[:gene_dim]
            else:
                pad = np.array([f'gene_{i}' for i in range(len(arr), gene_dim)], dtype=object)
                out = np.concatenate([arr, pad], axis=0)
            return out, f'{name} (fallback-shaped)'

    return np.array([f'gene_{i}' for i in range(gene_dim)], dtype=object), 'synthetic_placeholders'


# ==========================================
# condition 解析与结构化 embedding
# ==========================================
def _stable_seed_from_text(text):
    h = hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
    return int(h, 16)


def _deterministic_vec(token, dim, scale=1.0):
    rng = np.random.RandomState(_stable_seed_from_text(token))
    v = rng.randn(dim).astype(np.float32)
    n = np.linalg.norm(v) + 1e-8
    return scale * (v / n)


def _parse_condition(cond):
    """
    解析 condition 字符串，尽量兼容：
    - geneA_geneB_36
    - control_control_36
    """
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


def auto_select_heldout_condition(all_conditions):
    all_conditions = [str(c) for c in all_conditions]
    pert = [c for c in all_conditions if not _is_control_condition_name(c)]
    if not pert:
        raise RuntimeError('无法自动选择 held-out condition：没有找到 perturbation condition')
    from collections import Counter
    counts = Counter(pert)
    # 优先选择样本数较多且有匹配 control 的 perturbation condition
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    for cond, _ in ranked:
        if infer_matching_control_condition(all_conditions, cond) is not None:
            return cond
    return ranked[0][0]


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
    """
    不再使用随机 lookup embedding，而是使用“可泛化”的结构化 condition 编码：
    embedding = gene1 + gene2 + pair + time
    """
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


# ==========================================
# condition-aware 索引 / sampler / 评估集构造
# ==========================================
def build_condition_index(adata, cond_dim):
    if "condition" not in adata.obs.columns:
        raise ValueError("adata.obs 必须包含 condition")

    obs = adata.obs
    cond_arr = obs["condition"].astype(str).to_numpy()

    if "timepoint" in obs.columns:
        tp_series = obs["timepoint"].astype(str)
        tp_arr = tp_series.to_numpy()
        tp_arr = np.array([
            v if str(v).lower() not in {"nan", "none", ""} else (_infer_timepoint_from_condition(c) or "0")
            for v, c in zip(tp_arr, cond_arr)
        ])
    else:
        tp_arr = np.array([_infer_timepoint_from_condition(c) or "0" for c in cond_arr])

    if "is_control" in obs.columns:
        ctrl_mask = obs["is_control"].astype(bool).to_numpy()
    else:
        ctrl_mask = np.array([_is_control_condition_name(c) for c in cond_arr], dtype=bool)

    X = adata.obsm["X_aligned"] if "X_aligned" in adata.obsm else adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)

    control_by_tp = {}
    for tp in np.unique(tp_arr[ctrl_mask]):
        idx = np.where(ctrl_mask & (tp_arr == tp))[0]
        if len(idx) > 0:
            control_by_tp[str(tp)] = idx.astype(np.int64)

    pert_by_cond = {}
    unique_pert_conds = np.unique(cond_arr[~ctrl_mask])
    for cond in unique_pert_conds:
        idx = np.where((cond_arr == cond) & (~ctrl_mask))[0].astype(np.int64)
        if len(idx) == 0:
            continue

        tp_vals, counts = np.unique(tp_arr[idx], return_counts=True)
        tp_major = str(tp_vals[np.argmax(counts)])

        pert_by_cond[str(cond)] = {
            "timepoint": tp_major,
            "indices": idx,
            "n_cells": len(idx),
        }

    all_ctrl_idx = np.where(ctrl_mask)[0].astype(np.int64)
    all_pert_idx = np.where(~ctrl_mask)[0].astype(np.int64)

    cond_to_emb = {}
    all_conditions = sorted(list(set(cond_arr.tolist())))
    for cond in all_conditions:
        cond_to_emb[cond] = structured_condition_embedding(cond, cond_dim)

    return {
        "X": X,
        "obs": obs,
        "cond_dim": cond_dim,
        "conditions": cond_arr,
        "timepoints": tp_arr,
        "ctrl_mask": ctrl_mask,
        "control_by_tp": control_by_tp,
        "pert_by_cond": pert_by_cond,
        "all_ctrl_idx": all_ctrl_idx,
        "all_pert_idx": all_pert_idx,
        "cond_to_emb": cond_to_emb,
    }


def build_condition_sampler(index, seed=42):
    rng = np.random.RandomState(seed)
    cond_names = sorted(list(index["pert_by_cond"].keys()))
    X = index["X"]
    control_by_tp = index["control_by_tp"]
    all_ctrl = index["all_ctrl_idx"]
    pert_by_cond = index["pert_by_cond"]
    cond_to_emb = index["cond_to_emb"]

    def sampler(batch_size):
        cond = cond_names[rng.randint(len(cond_names))]
        info = pert_by_cond[cond]
        tp = info["timepoint"]

        pert_pool = info["indices"]
        ctrl_pool = control_by_tp.get(tp, all_ctrl)

        pert_idx = rng.choice(pert_pool, size=batch_size, replace=(len(pert_pool) < batch_size))
        ctrl_idx = rng.choice(ctrl_pool, size=batch_size, replace=(len(ctrl_pool) < batch_size))

        cond_emb = np.repeat(cond_to_emb[cond][None, :], batch_size, axis=0).astype(np.float32)
        return (
            X[ctrl_idx].astype(np.float32),
            X[pert_idx].astype(np.float32),
            cond_emb,
            {"condition": cond, "timepoint": tp},
        )

    return sampler


def choose_seen_condition(index, exclude=None):
    exclude = set() if exclude is None else set(exclude)
    candidates = []
    for cond, info in index["pert_by_cond"].items():
        if cond in exclude:
            continue
        candidates.append((cond, info["n_cells"]))
    if not candidates:
        return None
    candidates = sorted(candidates, key=lambda x: x[1], reverse=True)
    return candidates[0][0]


def sample_condition_eval_data(index, condition, n_eval=512, seed=0):
    if condition not in index["pert_by_cond"]:
        raise ValueError(f"Condition not found in index: {condition}")

    rng = np.random.RandomState(seed)
    info = index["pert_by_cond"][condition]
    tp = info["timepoint"]

    ctrl_pool = index["control_by_tp"].get(tp, index["all_ctrl_idx"])
    pert_pool = info["indices"]

    n = min(n_eval, len(ctrl_pool), len(pert_pool))
    if n <= 0:
        raise ValueError(f"No evaluation cells for condition={condition}")

    ctrl_idx = rng.choice(ctrl_pool, size=n, replace=False)
    pert_idx = rng.choice(pert_pool, size=n, replace=False)

    x_ctrl = index["X"][ctrl_idx].astype(np.float32)
    x_pert = index["X"][pert_idx].astype(np.float32)
    cond_emb = np.repeat(index["cond_to_emb"][condition][None, :], n, axis=0).astype(np.float32)

    return {
        "condition": condition,
        "timepoint": tp,
        "x_ctrl": x_ctrl,
        "x_pert": x_pert,
        "cond_emb": cond_emb,
        "n_eval": n,
    }


# ==========================================
# 评估函数：seen / held-out 都用这个
# ==========================================
def compute_all_metrics(real, pred, label="Model"):
    real_mean = real.mean(axis=0)
    pred_mean = pred.mean(axis=0)

    pearson_r, _ = pearsonr(real_mean, pred_mean)
    spearman_r, _ = spearmanr(real_mean, pred_mean)
    mse = mean_squared_error(real, pred)
    mae = mean_absolute_error(real, pred)
    r2 = r2_score(real.flatten(), pred.flatten())

    combined = np.vstack([real, pred])
    pca = PCA(n_components=2)
    combined_pca = pca.fit_transform(combined)
    real_pca = combined_pca[:len(real)]
    pred_pca = combined_pca[len(real):]
    pca_dist = cdist(real_pca, pred_pca, metric="euclidean").min(axis=1).mean()

    try:
        from sklearn.metrics.pairwise import rbf_kernel
        gamma_rbf = 1.0 / real.shape[1]
        K_xx = rbf_kernel(real, real, gamma=gamma_rbf)
        K_yy = rbf_kernel(pred, pred, gamma=gamma_rbf)
        K_xy = rbf_kernel(real, pred, gamma=gamma_rbf)
        mmd = K_xx.mean() + K_yy.mean() - 2 * K_xy.mean()
    except Exception:
        mmd = float("nan")

    try:
        dist_xy = cdist(real, pred, metric="euclidean").mean()
        dist_xx = cdist(real, real, metric="euclidean").mean()
        dist_yy = cdist(pred, pred, metric="euclidean").mean()
        e_dist = 2 * dist_xy - dist_xx - dist_yy
    except Exception:
        e_dist = float("nan")

    metrics = {
        "pearson_r": float(pearson_r),
        "spearman_r": float(spearman_r),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mae),
        "r2": float(r2),
        "pca_dist": float(pca_dist),
        "mmd": float(mmd),
        "e_dist": float(e_dist),
    }

    print(f"\n{label} Metric:")
    print(f"   Pearson r  = {pearson_r:.4f}")
    print(f"   Spearman r = {spearman_r:.4f}")
    print(f"   MSE        = {mse:.4f}")
    print(f"   RMSE       = {np.sqrt(mse):.4f}")
    print(f"   MAE        = {mae:.4f}")
    print(f"   R²         = {r2:.4f}")
    print(f"   PCA距离    = {pca_dist:.4f}")
    print(f"   MMD        = {mmd:.6f}")
    print(f"   E-distance = {e_dist:.4f}")

    return metrics


def evaluate_condition(trainer, index, condition, n_eval=512, n_steps=100, seed=0, label=None):
    import os
    import anndata as ad
    import pandas as pd
    import numpy as np

    pack = sample_condition_eval_data(
        index,
        condition,
        n_eval=n_eval,
        seed=seed
    )

    pred = trainer.predict(
        pack["x_ctrl"],
        pack["cond_emb"],
        n_steps=n_steps
    )

    pred = np.array(pred)

    metrics = compute_all_metrics(
        pack["x_pert"],
        pred,
        label=label or f"Condition {condition}"
    )

    metrics["condition"] = condition
    metrics["timepoint"] = pack["timepoint"]
    metrics["n_eval"] = pack["n_eval"]

    # =========================================================
    # EXPORT H5AD
    # =========================================================

    export_dir = os.path.join(
        os.getcwd(),
        "flowbox_eval_exports"
    )

    os.makedirs(export_dir, exist_ok=True)

    adata_pred = ad.AnnData(pred)

    adata_pred.obs["condition"] = condition
    adata_pred.obs["timepoint"] = str(pack["timepoint"])

    h5ad_path = os.path.join(
        export_dir,
        f"pred_{condition}.h5ad"
    )

    adata_pred.write_h5ad(h5ad_path)

    # =========================================================
    # EXPORT METRICS CSV
    # =========================================================

    metrics_df = pd.DataFrame([metrics])

    csv_path = os.path.join(
        export_dir,
        f"metrics_{condition}.csv"
    )

    metrics_df.to_csv(csv_path, index=False)

    print(f"Saved prediction h5ad: {h5ad_path}")
    print(f"Saved metrics csv: {csv_path}")

    return metrics



def _relative_metric_score(metric_name, value_on, value_off=None):
    metric_name = str(metric_name).lower()
    value_on = float(value_on)
    if value_off is not None and not np.isnan(value_off):
        value_off = float(value_off)

    larger_better = metric_name in {"pearson_r", "spearman_r", "r2", "ranking_accuracy"}

    if value_off is None or np.isnan(value_off):
        if larger_better:
            return float(np.clip(value_on * 100.0, 0.0, 100.0))
        scale = max(abs(value_on), 1.0)
        return float(np.clip(100.0 * np.exp(-abs(value_on) / scale), 0.0, 100.0))

    denom = abs(value_off) + 1e-10
    if larger_better:
        rel = (value_on - value_off) / denom
    else:
        rel = (value_off - value_on) / denom
    return float(np.clip(50.0 + 50.0 * rel, 0.0, 100.0))


def print_condition_comparison(title, metrics_on, metrics_off):
    log("\n" + "=" * 60)
    log(title)
    log("=" * 60)
    print(f"\n{'Metric':>15s} | {'Potential ON':>12s} | {'Potential OFF':>12s} | {'Outcome':>18s}")
    print("-" * 68)
    for key in ["pearson_r", "rmse", "r2", "mmd", "e_dist", "pca_dist"]:
        v_on = float(metrics_on[key])
        v_off = float(metrics_off[key])
        larger_better = key in ["pearson_r", "r2"]
        if larger_better:
            rel = (v_on - v_off) / (abs(v_off) + 1e-10) * 100.0
            improved = v_on >= v_off
        else:
            rel = (v_off - v_on) / (abs(v_off) + 1e-10) * 100.0
            improved = v_on <= v_off
        arrow = "↑" if larger_better else "↓"
        verdict = "better" if improved else "worse"
        print(f"{key:>15s} | {v_on:12.4f} | {v_off:12.4f} | {arrow} {verdict:>6s} {abs(rel):7.1f}%")



def _metric_larger_better(metric_name):
    return str(metric_name).lower() in {"pearson_r", "spearman_r", "r2"}


def _is_metric_improved(metric_name, current, best, min_delta):
    if best is None:
        return True
    if _metric_larger_better(metric_name):
        return current > (best + min_delta)
    return current < (best - min_delta)


def _jsonify_metrics(obj):
    if isinstance(obj, dict):
        return {k: _jsonify_metrics(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify_metrics(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def train_with_early_stopping(
    trainer,
    data_ctrl,
    data_pert,
    cond_embeddings,
    train_index,
    test_index,
    seen_condition,
    heldout_condition,
    num_iterations,
    batch_size,
    log_freq,
    save_dir,
    condition_sampler,
    eval_freq,
    patience,
    metric_name,
    min_delta,
    n_eval,
    n_steps,
    seed,
    enable_early_stop=True,
):
    os.makedirs(save_dir, exist_ok=True)
    latest_ckpt = os.path.join(save_dir, "last_model.pkl")
    best_ckpt = os.path.join(save_dir, "best_model.pkl")
    records_json = os.path.join(save_dir, "early_stop_records.json")
    records_csv = os.path.join(save_dir, "early_stop_records.csv")

    done = 0
    eval_round = 0
    bad_rounds = 0
    best_metric = None
    best_iteration = None
    best_seen = None
    best_heldout = None
    records = []

    while done < num_iterations:
        chunk = int(min(eval_freq, num_iterations - done))
        eval_round += 1
        chunk_dir = os.path.join(save_dir, f"chunk_{eval_round:03d}_iter_{done + chunk:06d}")
        _trainer_train(
            trainer,
            data_ctrl=data_ctrl,
            data_pert=data_pert,
            cond_embeddings=cond_embeddings,
            num_iterations=chunk,
            batch_size=batch_size,
            log_freq=log_freq,
            save_dir=chunk_dir,
            condition_sampler=condition_sampler,
        )
        done += chunk

        seen_metrics = evaluate_condition(
            trainer,
            train_index,
            seen_condition,
            n_eval=n_eval,
            n_steps=n_steps,
            seed=seed,
            label=f"seen {seen_condition} @iter{done}",
        )
        heldout_metrics = evaluate_condition(
            trainer,
            test_index,
            heldout_condition,
            n_eval=n_eval,
            n_steps=n_steps,
            seed=seed + 1,
            label=f"held-out {heldout_condition} @iter{done}",
        )
        current_metric = float(heldout_metrics[metric_name])
        improved = _is_metric_improved(metric_name, current_metric, best_metric, min_delta)

        trainer.save_checkpoint(
            latest_ckpt,
            extra={
                'iteration': done,
                'eval_round': eval_round,
                'metric_name': metric_name,
                'metric_value': current_metric,
                'seen_metrics': _jsonify_metrics(seen_metrics),
                'heldout_metrics': _jsonify_metrics(heldout_metrics),
            },
        )

        record = {
            'eval_round': eval_round,
            'iteration': done,
            'metric_name': metric_name,
            'metric_value': current_metric,
            'improved': bool(improved),
            'bad_rounds': int(bad_rounds),
            'seen_rmse': float(seen_metrics['rmse']),
            'heldout_rmse': float(heldout_metrics['rmse']),
            'seen_e_dist': float(seen_metrics['e_dist']),
            'heldout_e_dist': float(heldout_metrics['e_dist']),
            'seen_pca_dist': float(seen_metrics['pca_dist']),
            'heldout_pca_dist': float(heldout_metrics['pca_dist']),
            'seen_r2': float(seen_metrics['r2']),
            'heldout_r2': float(heldout_metrics['r2']),
            'seen_pearson_r': float(seen_metrics['pearson_r']),
            'heldout_pearson_r': float(heldout_metrics['pearson_r']),
        }
        records.append(record)
        with open(records_json, 'w', encoding='utf-8') as f:
            json.dump(_jsonify_metrics(records), f, indent=2, ensure_ascii=False)
        pd.DataFrame(records).to_csv(records_csv, index=False)

        if improved:
            best_metric = current_metric
            best_iteration = done
            best_seen = dict(seen_metrics)
            best_heldout = dict(heldout_metrics)
            bad_rounds = 0
            trainer.save_checkpoint(
                best_ckpt,
                extra={
                    'iteration': done,
                    'eval_round': eval_round,
                    'metric_name': metric_name,
                    'metric_value': current_metric,
                    'seen_metrics': _jsonify_metrics(best_seen),
                    'heldout_metrics': _jsonify_metrics(best_heldout),
                },
            )
            log(f"[BEST] iter={done} {metric_name}={current_metric:.6f} -> {best_ckpt}")
        else:
            bad_rounds += 1
            log(f"[NO IMPROVEMENT] iter={done} {metric_name}={current_metric:.6f} | bad_rounds={bad_rounds}/{patience}")

        if enable_early_stop and bad_rounds >= patience:
            log(f"[EARLY STOP] metric={metric_name}, best_iter={best_iteration}, best_value={best_metric:.6f}")
            break

    if os.path.exists(best_ckpt):
        trainer.load_checkpoint(best_ckpt)
        log(f"Reloaded best checkpoint: {best_ckpt}")

    final_seen = evaluate_condition(
        trainer,
        train_index,
        seen_condition,
        n_eval=n_eval,
        n_steps=n_steps,
        seed=seed,
        label=f"BEST seen {seen_condition}",
    )
    final_heldout = evaluate_condition(
        trainer,
        test_index,
        heldout_condition,
        n_eval=n_eval,
        n_steps=n_steps,
        seed=seed + 1,
        label=f"BEST held-out {heldout_condition}",
    )

    summary = {
        'best_metric_name': metric_name,
        'best_metric_value': float(best_metric) if best_metric is not None else None,
        'best_iteration': int(best_iteration) if best_iteration is not None else None,
        'final_iteration': int(done),
        'stopped_early': bool(enable_early_stop and done < num_iterations),
        'records_json': records_json,
        'records_csv': records_csv,
        'best_ckpt': best_ckpt,
        'latest_ckpt': latest_ckpt,
        'seen_metrics': final_seen,
        'heldout_metrics': final_heldout,
    }
    with open(os.path.join(save_dir, 'early_stop_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(_jsonify_metrics(summary), f, indent=2, ensure_ascii=False)
    return summary

# ==========================================
# 安全绘图函数
# ==========================================

def safe_plot_trajectory_decomposition(
    trainer,
    data_ctrl,
    cond_emb=None,
    data_pert=None,
    save_path="viz_06_trajectory_decomposition.png",
    n_cells=5,
    n_steps=30,
    embed_method="spectral",
    projection_dims=3,
    max_background=1200,
):
    """
    直接委托 guided_flow.plot_trajectory_decomposition。
    分解始终在 gene space 中完成，只在显示阶段投影到 2D / 3D。
    """
    try:
        return gf.plot_trajectory_decomposition(
            trainer=trainer,
            data_ctrl=np.asarray(data_ctrl, dtype=np.float32),
            cond_emb=None if cond_emb is None else np.asarray(cond_emb, dtype=np.float32),
            data_pert=None if data_pert is None else np.asarray(data_pert, dtype=np.float32),
            save_path=save_path,
            n_cells=n_cells,
            n_steps=n_steps,
            embed_method=embed_method,
            projection_dims=projection_dims,
            max_background=max_background,
        )
    except TypeError:
        log("  advanced trajectory decomposition signature unavailable, fallback to legacy 2D PCA version")
        return gf.plot_trajectory_decomposition(
            trainer,
            np.asarray(data_ctrl, dtype=np.float32),
            save_path=save_path,
            n_cells=n_cells,
            n_steps=n_steps,
        )


def safe_plot_trajectory_on_landscape(
    trainer,
    data_ctrl,
    data_pert=None,
    initial_params=None,
    save_path="viz_09_trajectory_landscape.png",
    n_grid=35,
    n_trajectories=8,
    n_steps=30,
):
    from mpl_toolkits.mplot3d import Axes3D  # noqa

    def _to_scalar_local(x):
        arr = np.asarray(x)
        return float(arr.reshape(-1)[0])

    def _subsample_local(arr, max_n, seed=42):
        if len(arr) <= max_n:
            return arr
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(arr), max_n, replace=False)
        idx.sort()
        return arr[idx]

    fig = plt.figure(figsize=(20, 8))

    combined = _subsample_local(
        np.vstack([data_ctrl, data_pert]) if data_pert is not None else data_ctrl,
        min(2000, len(data_ctrl) + (len(data_pert) if data_pert is not None else 0)),
    )
    pca = PCA(n_components=2)
    pca.fit(combined)
    ctrl_2d = pca.transform(_subsample_local(data_ctrl, min(2000, len(data_ctrl))))

    model_params = _get_plot_model_params(trainer)

    x_min, x_max = ctrl_2d[:, 0].min() - 2, ctrl_2d[:, 0].max() + 2
    y_min, y_max = ctrl_2d[:, 1].min() - 2, ctrl_2d[:, 1].max() + 2

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, n_grid),
        np.linspace(y_min, y_max, n_grid),
    )
    grid_2d = np.column_stack([xx.ravel(), yy.ravel()])
    grid_gene = pca.inverse_transform(grid_2d)

    phi_values = []
    for i in range(0, len(grid_gene), 100):
        bx = jnp.array(grid_gene[i:i+100])
        bs = bx.shape[0]
        _, comp = trainer.model.apply(
            {"params": model_params},
            bx,
            jnp.full(bs, 0.5),
            jnp.zeros((bs, trainer.model.condition_dim)),
            training=False,
            return_components=True,
        )
        phi_values.append(np.array(comp["phi"]).reshape(-1))
    phi_grid = np.concatenate(phi_values).reshape(n_grid, n_grid)

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.plot_surface(xx, yy, phi_grid, cmap="viridis", alpha=0.55, linewidth=0.1)

    traj_indices = np.random.RandomState(42).choice(
        len(data_ctrl),
        size=min(n_trajectories, len(data_ctrl)),
        replace=False,
    )

    mat_data = {
        "xx": xx,
        "yy": yy,
        "phi_grid": phi_grid,
        "ctrl_2d": ctrl_2d,
    }

    for k, idx in enumerate(traj_indices):
        x = jnp.array(data_ctrl[idx:idx+1])
        cond = jnp.zeros((1, trainer.model.condition_dim))

        traj2d = []
        phi_along = []

        for si in range(n_steps + 1):
            t = jnp.array([si / n_steps])
            _, comp = trainer.model.apply(
                {"params": model_params},
                x, t, cond,
                training=False,
                return_components=True,
            )
            traj2d.append(pca.transform(np.array(x))[0])
            phi_along.append(_to_scalar_local(comp["phi"]))

            if si < n_steps:
                v = trainer.model.apply(
                    {"params": model_params},
                    x, t, cond,
                    training=False,
                )
                x = x + (1.0 / n_steps) * v

        traj2d = np.asarray(traj2d)
        phi_along = np.asarray(phi_along)

        ax1.plot(traj2d[:, 0], traj2d[:, 1], phi_along, lw=2.0)
        ax1.scatter(traj2d[0, 0], traj2d[0, 1], phi_along[0], c="green", s=40)
        ax1.scatter(traj2d[-1, 0], traj2d[-1, 1], phi_along[-1], c="red", s=60)

        mat_data[f"traj{k+1}_pos"] = traj2d
        mat_data[f"traj{k+1}_phi"] = phi_along

    ax1.set_title("3D landscape + trajectories")
    ax1.set_xlabel("PC1")
    ax1.set_ylabel("PC2")
    ax1.set_zlabel("Phi")

    ax2 = fig.add_subplot(1, 2, 2)
    contour = ax2.contourf(xx, yy, phi_grid, levels=30, cmap="viridis", alpha=0.6)
    plt.colorbar(contour, ax=ax2)
    ax2.scatter(ctrl_2d[:, 0], ctrl_2d[:, 1], s=5, alpha=0.25, label="Control")

    if data_pert is not None:
        pert_2d = pca.transform(_subsample_local(data_pert, min(2000, len(data_pert))))
        ax2.scatter(pert_2d[:, 0], pert_2d[:, 1], s=5, alpha=0.25, label="Perturbed")
        mat_data["pert_2d"] = pert_2d

    for k in range(len(traj_indices)):
        traj2d = mat_data[f"traj{k+1}_pos"]
        ax2.plot(traj2d[:, 0], traj2d[:, 1], lw=1.5)
        ax2.scatter(traj2d[0, 0], traj2d[0, 1], c="green", s=25)
        ax2.scatter(traj2d[-1, 0], traj2d[-1, 1], c="red", s=35)

    ax2.set_title("Top-view trajectories")
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()

    mat_path = save_path.replace(".png", ".mat")
    savemat(mat_path, mat_data)
    log(f"  MAT saved: {mat_path}")
    log(f"Saved: {save_path}")


# ==========================================
# 自定义消融实验（condition-specific）
# ==========================================
def plot_custom_ablation_results(results, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    panels = [
        ("heldout_rmse", "Held-out RMSE (lower=better)", axes[0]),
        ("seen_rmse", "Seen-condition RMSE (lower=better)", axes[1]),
    ]

    for key, title, ax in panels:
        on_vals = np.array([x[key] for x in results["enabled"]], dtype=np.float64)
        off_vals = np.array([x[key] for x in results["disabled"]], dtype=np.float64)

        mean_on, std_on = on_vals.mean(), on_vals.std()
        mean_off, std_off = off_vals.mean(), off_vals.std()

        ax.bar(
            [0, 1],
            [mean_on, mean_off],
            yerr=[std_on, std_off],
            color=["#4CAF50", "#9E9E9E"],
            capsize=8,
            edgecolor="black",
            linewidth=1.2,
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Potential ON", "Potential OFF"])
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

        try:
            _, p = ttest_ind(off_vals, on_vals, alternative="greater")
            ax.text(0.5, max(mean_on + std_on, mean_off + std_off) * 1.05, f"p={p:.4g}", ha="center")
        except Exception:
            pass

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()

    mat_path = save_path.replace(".png", ".mat")
    savemat(
        mat_path,
        {
            "heldout_rmse_on": np.array([x["heldout_rmse"] for x in results["enabled"]]),
            "heldout_rmse_off": np.array([x["heldout_rmse"] for x in results["disabled"]]),
            "seen_rmse_on": np.array([x["seen_rmse"] for x in results["enabled"]]),
            "seen_rmse_off": np.array([x["seen_rmse"] for x in results["disabled"]]),
        },
    )
    log(f"  MAT saved: {mat_path}")
    log(f"Saved: {save_path}")


def run_condition_specific_ablation(
    train_ctrl,
    train_pert,
    cond_embeddings,
    condition_sampler,
    train_index,
    test_index,
    heldout_condition,
    seen_condition,
    gene_dim,
    cond_dim,
    n_repeats=5,
    num_iterations=30000,
    batch_size=128,
    log_freq=30000,
    save_dir="./ablation",
):
    os.makedirs(save_dir, exist_ok=True)
    results = {"enabled": [], "disabled": []}

    log("=" * 70)
    log("Condition-specific Ablation Experiment")
    log(f"Repeats: {n_repeats}")
    log(f"Iterations: {num_iterations}")
    log(f"Seen condition: {seen_condition}")
    log(f"Held-out condition: {heldout_condition}")
    log("=" * 70)

    for repeat in range(n_repeats):
        seed = 42 + repeat

        for enable in [True, False]:
            label = "enabled" if enable else "disabled"
            repeat_status = 'ON' if enable else 'OFF'
            log(f"\n--- Repeat {repeat+1}/{n_repeats}, Potential: {repeat_status} ---")

            model = _make_model(
                gene_dim=gene_dim,
                latent_dim=256,
                condition_dim=cond_dim,
                hidden_dims=(256, 256),
                encoder_hidden=(512, 256),
                decoder_hidden=(256, 512),
                time_embed_dim=256,
                gamma=0.1 if enable else 0.0,
                enable_dissipation=enable,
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

            trainer = _make_trainer(
                model=model,
                learning_rate=2e-4,
                weight_decay=1e-4,
                ranking_margin=args.margin if enable else 0.0,
                gamma=0.1 if enable else 0.0,
                warmup_steps=args.warmup_steps,
                ema_decay=args.ema_decay,
                endpoint_alignment_weight=args.endpoint_alignment_weight,
                gate_reg_weight=args.gate_reg_weight,
                rollout_steps_train=args.rollout_steps_train,
                seed=seed,
            )

      

            try:
                _trainer_train(
                    trainer,
                    data_ctrl=train_ctrl,
                    data_pert=train_pert,
                    cond_embeddings=cond_embeddings,
                    num_iterations=num_iterations,
                    batch_size=batch_size,
                    log_freq=log_freq,
                    save_dir=os.path.join(save_dir, f"repeat_{repeat}_{label}"),
                    condition_sampler=condition_sampler,
                )
            except Exception:
                print(f"\n[ABLATION TRAIN ERROR] repeat={repeat}, label={label}")
                traceback.print_exc()
                raise

            seen_metrics = evaluate_condition(
                trainer,
                train_index,
                seen_condition,
                n_eval=args.n_eval,
                n_steps=args.eval_steps,
                seed=repeat,
                label=f"{label.upper()} seen {seen_condition}",
            )

            heldout_metrics = evaluate_condition(
                trainer,
                test_index,
                heldout_condition,
                n_eval=args.n_eval,
                n_steps=args.eval_steps,
                seed=repeat,
                label=f"{label.upper()} held-out {heldout_condition}",
            )

            row = {
                "repeat": repeat,
                "seen_rmse": seen_metrics["rmse"],
                "seen_mse": seen_metrics["mse"],
                "seen_pca_dist": seen_metrics["pca_dist"],
                "heldout_rmse": heldout_metrics["rmse"],
                "heldout_mse": heldout_metrics["mse"],
                "heldout_pca_dist": heldout_metrics["pca_dist"],
                "heldout_mmd": heldout_metrics["mmd"],
                "heldout_e_dist": heldout_metrics["e_dist"],
            }

            if enable:
                row["learned_direction"] = trainer.history["learned_direction"][-1]
                row["direction_weight"] = trainer.history["direction_weight"][-1]

            results[label].append(row)

    # 统计检验
    log("\n" + "=" * 70)
    log("Ablation Statistical Test")
    log("=" * 70)

    heldout_on = np.array([x["heldout_rmse"] for x in results["enabled"]], dtype=np.float64)
    heldout_off = np.array([x["heldout_rmse"] for x in results["disabled"]], dtype=np.float64)

    seen_on = np.array([x["seen_rmse"] for x in results["enabled"]], dtype=np.float64)
    seen_off = np.array([x["seen_rmse"] for x in results["disabled"]], dtype=np.float64)

    print("\nHeld-out RMSE:")
    print(f"  ON:  {heldout_on.mean():.4f} +/- {heldout_on.std():.4f}")
    print(f"  OFF: {heldout_off.mean():.4f} +/- {heldout_off.std():.4f}")
    try:
        _, p_heldout = ttest_ind(heldout_off, heldout_on, alternative="greater")
        print(f"  p={p_heldout:.6f}")
    except Exception:
        p_heldout = np.nan

    print("\nSeen-condition RMSE:")
    print(f"  ON:  {seen_on.mean():.4f} +/- {seen_on.std():.4f}")
    print(f"  OFF: {seen_off.mean():.4f} +/- {seen_off.std():.4f}")
    try:
        _, p_seen = ttest_ind(seen_off, seen_on, alternative="greater")
        print(f"  p={p_seen:.6f}")
    except Exception:
        p_seen = np.nan

    out = {
        "results": results,
        "p_heldout_rmse": float(p_heldout) if not np.isnan(p_heldout) else None,
        "p_seen_rmse": float(p_seen) if not np.isnan(p_seen) else None,
    }

    with open(os.path.join(save_dir, "custom_ablation_results.json"), "w") as f:
        json.dump(out, f, indent=2)

    return out


# ==========================================
# 1. 加载数据
# ==========================================
log("\n" + "=" * 60)
log("加载数据")
log("=" * 60)

use_cache = not args.no_cache
cache_exists = all(os.path.exists(p) for p in [X_NPY_PATH, OBS_PKL_PATH, VAR_PKL_PATH, UNS_PKL_PATH])

if use_cache and cache_exists:
    adata = load_from_cache()
else:
    adata = load_h5ad(args.data_path, n_sample=args.n_sample)
    if use_cache:
        save_cache(adata)

log(f"Total data: {adata.shape}")

if "condition" in adata.obs.columns:
    cond_counts = adata.obs["condition"].value_counts()
    log(f"\nCondition distribution ({len(cond_counts)} conditions):")
    for cond, cnt in cond_counts.items():
        marker = " <- TEST" if (str(args.test_condition) not in {"<auto>", "auto"} and args.test_condition in str(cond)) else ""
        log(f"  {cond}: {cnt:,}{marker}")

test_cond = args.test_condition
if str(test_cond).strip().lower() in {"<auto>", "auto", "none", ""}:
    test_cond = auto_select_heldout_condition(adata.obs["condition"].astype(str).tolist())
    log(f"Auto selected held-out condition: {test_cond}")
test_ctrl_cond = infer_matching_control_condition(adata.obs["condition"].astype(str).tolist(), test_cond)
if test_ctrl_cond is None:
    raise RuntimeError(f"无法为 held-out condition={test_cond} 推断匹配的 control condition")

if "condition" in adata.obs.columns:
    train_mask = (~adata.obs["condition"].isin([test_cond])).to_numpy()
    test_mask = (adata.obs["condition"].isin([test_cond, test_ctrl_cond])).to_numpy()
    adata_train = adata[train_mask]
    adata_test = adata[test_mask].copy()
else:
    adata_train = adata
    adata_test = adata.copy()

log(f"\nTrain: {adata_train.n_obs:,} cells")
log(f"Test:  {adata_test.n_obs:,} cells (held-out: {test_cond})")

cond_dim = args.latent_dim
train_index = build_condition_index(adata_train, cond_dim=cond_dim)
test_index = build_condition_index(adata_test, cond_dim=cond_dim)

data_ctrl = train_index["X"][train_index["all_ctrl_idx"]].astype(np.float32)
data_pert = train_index["X"][train_index["all_pert_idx"]].astype(np.float32)
gene_dim = data_ctrl.shape[1]
gene_names, gene_name_source = resolve_gene_names_from_adata(adata, gene_dim)

condition_sampler = build_condition_sampler(train_index, seed=42)

seen_condition = choose_seen_condition(train_index, exclude={test_cond})
if seen_condition is None:
    raise RuntimeError("无法选择 seen condition，请检查训练数据。")

train_pert_conditions = sorted(list(train_index["pert_by_cond"].keys()))
cond_embeddings = np.stack(
    [structured_condition_embedding(cond, cond_dim) for cond in train_pert_conditions],
    axis=0,
).astype(np.float32)

log("\n" + "=" * 60)
log("数据摘要")
log("=" * 60)
log(f"  gene_dim:   {gene_dim}")
log(f"  n_ctrl:     {data_ctrl.shape[0]:,}")
log(f"  n_pert:     {data_pert.shape[0]:,}")
log(f"  total mem:  {(data_ctrl.nbytes + data_pert.nbytes) / 1024**3:.2f} GB")
log(f"  cond_dim:   {cond_dim}")
log(f"  train perturb conditions: {len(train_pert_conditions)}")
log(f"  seen eval condition: {seen_condition}")
log(f"  held-out test condition: {test_cond}")
log(f"  matched control condition: {test_ctrl_cond}")
log(f"  gene name source: {gene_name_source}")

need_keep_train_for_baseline = args.use_cellflow and CELLFLOW_AVAILABLE and MODE == "full" and ("condition" in adata.obs.columns)
if not need_keep_train_for_baseline:
    # 训练索引和 test 索引已经 materialize 完了
    del adata_train
    gc.collect()

metrics_enabled = None
metrics_disabled = None
heldout_on = None
heldout_off = None
seen_on = None
seen_off = None
trainer_enabled = None
trainer_disabled = None
gradient_report = None
custom_ablation = None
transition_gene_program = None
initial_params = None

# ==========================================
# 2. 模式分发
# ==========================================
if MODE == "train_only":
    log("\n" + "=" * 60)
    log("Train Only Mode")
    log("=" * 60)

    model_enabled = _make_model(
        gene_dim=gene_dim,
        latent_dim=args.latent_dim,
        condition_dim=cond_dim,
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

    trainer_enabled = _make_trainer(
        model=model_enabled,
        learning_rate=2e-4,
        weight_decay=1e-4,
        ranking_margin=args.margin,
        gamma=args.gamma,
        warmup_steps=args.warmup_steps,
        ema_decay=args.ema_decay,
        endpoint_alignment_weight=args.endpoint_alignment_weight,
        gate_reg_weight=args.gate_reg_weight,
        rollout_steps_train=args.rollout_steps_train,
        seed=42,
    )

    train_only_sampler = condition_sampler if args.use_condition_sampler_train_only else None

    train_only_result = train_with_early_stopping(
        trainer=trainer_enabled,
        data_ctrl=data_ctrl,
        data_pert=data_pert,
        cond_embeddings=cond_embeddings,
        train_index=train_index,
        test_index=test_index,
        seen_condition=seen_condition,
        heldout_condition=test_cond,
        num_iterations=CURRENT_EPOCHS,
        batch_size=args.batch_size,
        log_freq=args.log_freq,
        save_dir=os.path.join(SAVE_DIR, "train_only_enabled"),
        condition_sampler=train_only_sampler,
        eval_freq=args.early_stop_eval_freq,
        patience=args.early_stop_patience,
        metric_name=args.early_stop_metric,
        min_delta=args.early_stop_min_delta,
        n_eval=args.n_eval,
        n_steps=args.eval_steps,
        seed=42,
        enable_early_stop=not args.disable_early_stop,
    )
    seen_on = train_only_result["seen_metrics"]
    heldout_on = train_only_result["heldout_metrics"]

    log("Train-only finished.")

elif MODE == "quick":
    log("\n" + "=" * 60)
    log("Quick Validation Mode")
    log("=" * 60)

    model_enabled = _make_model(
        gene_dim=gene_dim,
        latent_dim=args.latent_dim,
        condition_dim=cond_dim,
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
    )

    trainer_enabled = _make_trainer(
        model=model_enabled,
        learning_rate=2e-4,
        weight_decay=1e-4,
        ranking_margin=args.margin,
        gamma=args.gamma,
        warmup_steps=args.warmup_steps,
        ema_decay=args.ema_decay,
        endpoint_alignment_weight=args.endpoint_alignment_weight,
        gate_reg_weight=args.gate_reg_weight,
        rollout_steps_train=args.rollout_steps_train,
        seed=42,
    )

    quick_result = train_with_early_stopping(
        trainer=trainer_enabled,
        data_ctrl=data_ctrl,
        data_pert=data_pert,
        cond_embeddings=cond_embeddings,
        train_index=train_index,
        test_index=test_index,
        seen_condition=seen_condition,
        heldout_condition=test_cond,
        num_iterations=CURRENT_EPOCHS,
        batch_size=args.batch_size,
        log_freq=args.log_freq,
        save_dir=os.path.join(SAVE_DIR, "quick_enabled"),
        condition_sampler=condition_sampler,
        eval_freq=args.early_stop_eval_freq,
        patience=args.early_stop_patience,
        metric_name=args.early_stop_metric,
        min_delta=args.early_stop_min_delta,
        n_eval=args.n_eval,
        n_steps=args.eval_steps,
        seed=42,
        enable_early_stop=not args.disable_early_stop,
    )

    # 梯度检查：用 seen condition 构造样本 batch
    eval_pack = sample_condition_eval_data(train_index, seen_condition, n_eval=min(32, args.n_eval), seed=0)
    sample_batch = {
        "x_ctrl": jnp.array(eval_pack["x_ctrl"]),
        "x_pert": jnp.array(eval_pack["x_pert"]),
        "t": jnp.ones(eval_pack["x_ctrl"].shape[0]) * 0.5,
        "cond_emb": jnp.array(eval_pack["cond_emb"]),
    }
    gradient_report = check_gradient_flow(trainer_enabled, sample_batch)

    seen_on = quick_result["seen_metrics"]
    heldout_on = quick_result["heldout_metrics"]


    plot_training_dynamics(
        trainer_enabled.history,
        save_path=os.path.join(SAVE_DIR, "quick_training_dynamics.png"),
    )
    plot_architecture_diagram(
        gradient_report=gradient_report,
        save_path=os.path.join(SAVE_DIR, "quick_architecture.png"),
    )

    log("Quick validation complete!")


elif MODE == "full":
    log("\n" + "=" * 60)
    log("Full Experiment Mode (condition-specific evaluation)")
    log("=" * 60)

    # ===== Step 1: Potential ON =====
    log("\nStep 1/5: Train Potential ON")
    model_enabled = _make_model(
        gene_dim=gene_dim,
        latent_dim=args.latent_dim,
        condition_dim=cond_dim,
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
    )

    trainer_enabled = _make_trainer(
        model=model_enabled,
        learning_rate=2e-4,
        weight_decay=1e-4,
        ranking_margin=args.margin,
        gamma=args.gamma,
        warmup_steps=args.warmup_steps,
        ema_decay=args.ema_decay,
        endpoint_alignment_weight=args.endpoint_alignment_weight,
        gate_reg_weight=args.gate_reg_weight,
        rollout_steps_train=args.rollout_steps_train,
        seed=42,
    )

    sample_pack = sample_condition_eval_data(
        train_index,
        seen_condition,
        n_eval=min(args.batch_size, args.n_eval),
        seed=0,
    )

    log("Step 1A: before init_model")
    trainer_enabled.init_model(
        jnp.array(sample_pack["x_ctrl"]),
        jnp.array(sample_pack["cond_emb"]),
    )
    log("Step 1B: after init_model")

    initial_params = jax.tree_util.tree_map(lambda x: x.copy(), trainer_enabled._params)

    log("Step 1C: before _trainer_train")
    try:
        enabled_result = train_with_early_stopping(
            trainer=trainer_enabled,
            data_ctrl=data_ctrl,
            data_pert=data_pert,
            cond_embeddings=cond_embeddings,
            train_index=train_index,
            test_index=test_index,
            seen_condition=seen_condition,
            heldout_condition=test_cond,
            num_iterations=CURRENT_EPOCHS,
            batch_size=args.batch_size,
            log_freq=args.log_freq,
            save_dir=os.path.join(SAVE_DIR, "step1_enabled"),
            condition_sampler=condition_sampler,
            eval_freq=args.early_stop_eval_freq,
            patience=args.early_stop_patience,
            metric_name=args.early_stop_metric,
            min_delta=args.early_stop_min_delta,
            n_eval=args.n_eval,
            n_steps=args.eval_steps,
            seed=42,
            enable_early_stop=not args.disable_early_stop,
        )
    except Exception:
        print("\n[STEP1 TRAIN ERROR]")
        traceback.print_exc()
        raise
    log("Step 1D: after _trainer_train")

    # ===== Step 2: Potential OFF =====
    log("\nStep 2/5: Train Potential OFF")
    model_disabled = _make_model(
        gene_dim=gene_dim,
        latent_dim=args.latent_dim,
        condition_dim=cond_dim,
        hidden_dims=(256, 256),
        encoder_hidden=(512, 256),
        decoder_hidden=(256, 512),
        time_embed_dim=256,
        gamma=0.0,
        enable_dissipation=False,
        use_latent_bottleneck=True,
        dropout_rate=0.1,
        direction_weight_max=args.direction_weight_max,
        max_guidance_ratio=args.max_guidance_ratio,
    )

    trainer_disabled = _make_trainer(
        model=model_disabled,
        learning_rate=2e-4,
        weight_decay=1e-4,
        ranking_margin=0.0,
        gamma=0.0,
        warmup_steps=args.warmup_steps,
        ema_decay=args.ema_decay,
        endpoint_alignment_weight=args.endpoint_alignment_weight,
        gate_reg_weight=args.gate_reg_weight,
        rollout_steps_train=args.rollout_steps_train,
        seed=42,
    )

    disabled_result = train_with_early_stopping(
        trainer=trainer_disabled,
        data_ctrl=data_ctrl,
        data_pert=data_pert,
        cond_embeddings=cond_embeddings,
        train_index=train_index,
        test_index=test_index,
        seen_condition=seen_condition,
        heldout_condition=test_cond,
        num_iterations=CURRENT_EPOCHS,
        batch_size=args.batch_size,
        log_freq=args.log_freq,
        save_dir=os.path.join(SAVE_DIR, "step2_disabled"),
        condition_sampler=condition_sampler,
        eval_freq=args.early_stop_eval_freq,
        patience=args.early_stop_patience,
        metric_name=args.early_stop_metric,
        min_delta=args.early_stop_min_delta,
        n_eval=args.n_eval,
        n_steps=args.eval_steps,
        seed=84,
        enable_early_stop=not args.disable_early_stop,
    )

    # ===== Step 3: Gradient flow check =====
    log("\nStep 3/5: Gradient Flow Check")
    eval_pack = sample_condition_eval_data(train_index, seen_condition, n_eval=min(32, args.n_eval), seed=1)
    sample_batch = {
        "x_ctrl": jnp.array(eval_pack["x_ctrl"]),
        "x_pert": jnp.array(eval_pack["x_pert"]),
        "t": jnp.ones(eval_pack["x_ctrl"].shape[0]) * 0.5,
        "cond_emb": jnp.array(eval_pack["cond_emb"]),
    }
    gradient_report = check_gradient_flow(trainer_enabled, sample_batch)

    # ===== Step 4: condition-specific ablation =====
    log("\nStep 4/5: Condition-specific Ablation")
    custom_ablation = run_condition_specific_ablation(
        train_ctrl=data_ctrl,
        train_pert=data_pert,
        cond_embeddings=cond_embeddings,
        condition_sampler=condition_sampler,
        train_index=train_index,
        test_index=test_index,
        heldout_condition=test_cond,
        seen_condition=seen_condition,
        gene_dim=gene_dim,
        cond_dim=cond_dim,
        n_repeats=args.n_ablation_repeats,
        num_iterations=CURRENT_EPOCHS,
        batch_size=args.batch_size,
        log_freq=args.ablation_log_freq,
        save_dir=os.path.join(SAVE_DIR, "step4_custom_ablation"),
    )

    # ===== Step 5: 核心可视化（主线收敛版） =====
    log("\nStep 5/5: Generate focused core visualizations")
    viz_dir = os.path.join(SAVE_DIR, "visualizations")
    os.makedirs(viz_dir, exist_ok=True)

    log("\n  [1/3] 2D field-potential...")
    try:
        plot_field_potential_2d(
            trainer_enabled,
            trainer_disabled,
            data_ctrl,
            data_pert,
            save_path=os.path.join(viz_dir, "viz_01_field_potential_2d.png"),
        )
    except Exception as e:
        log(f"  Skip: {e}")

    log("\n  [2/3] 3D landscape...")
    try:
        plot_3d_potential_landscape(
            trainer_enabled,
            data_ctrl,
            data_pert,
            initial_params=initial_params,
            save_path=os.path.join(viz_dir, "viz_02_3d_landscape.png"),
        )
    except Exception as e:
        log(f"  Skip: {e}")

    log("\n  [3/3] safe trajectory decomposition...")
    try:
        decomp_pack = sample_condition_eval_data(
            test_index,
            test_cond,
            n_eval=max(32, min(args.n_eval, 128)),
            seed=5,
        )
        safe_plot_trajectory_decomposition(
            trainer_enabled,
            decomp_pack["x_ctrl"],
            cond_emb=decomp_pack["cond_emb"],
            data_pert=decomp_pack.get("x_pert"),
            save_path=os.path.join(viz_dir, "viz_06_trajectory_decomposition.png"),
            n_cells=5,
            n_steps=30,
            embed_method=args.trajectory_embed_method,
            projection_dims=args.trajectory_projection_dims,
            max_background=args.trajectory_max_background,
        )
    except Exception as e:
        log(f"  Skip: {e}")

    transition_gene_program = None
    if args.skip_transition_analysis:
        log("\nStep 5.5/5: Skip transition gene program analysis (--skip_transition_analysis)")
    else:
        log("\nStep 5.5/5: Core transition gene program analysis")
        try:
            transition_pack = sample_condition_eval_data(
                test_index,
                test_cond,
                n_eval=max(48, min(args.n_eval, 160)),
                seed=11,
            )
            transition_gene_program = analyze_transition_gene_program(
                trainer_enabled=trainer_enabled,
                trainer_disabled=trainer_disabled,
                x_source=transition_pack["x_ctrl"],
                cond_emb=transition_pack["cond_emb"],
                gene_names=gene_names,
                condition_name=test_cond,
                save_dir=os.path.join(SAVE_DIR, "transition_gene_program"),
                n_cells=args.transition_n_cells,
                n_steps=args.transition_n_steps,
                top_k=args.transition_top_k,
                window_radius=args.transition_window_radius,
                enrich_top_n=args.transition_enrich_top_n,
                enrich_organism=args.transition_enrich_organism,
                enrich_gene_sets=args.transition_enrich_gene_sets if args.transition_full_outputs else '',
                timecourse_top_n=args.transition_timecourse_top_n,
                n_repeat_subsets=args.transition_repeat_subsets if args.transition_full_outputs else 0,
                repeat_n_cells=args.transition_repeat_cells,
                run_external_enrichment=args.transition_full_outputs,
                run_repeat_stability=args.transition_full_outputs,
            )
        except Exception as e:
            log(f"  Skip transition gene program analysis: {e}")
            transition_gene_program = None

    # ===== 最终评估：seen + held-out =====
    log("\n" + "=" * 60)
    log("最终评估（condition-specific）")
    log("=" * 60)

    seen_on = enabled_result["seen_metrics"]
    seen_off = disabled_result["seen_metrics"]

    heldout_on = enabled_result["heldout_metrics"]
    heldout_off = disabled_result["heldout_metrics"]

    print_condition_comparison(f"Seen condition comparison: {seen_condition}", seen_on, seen_off)
    print_condition_comparison(f"Held-out condition comparison: {test_cond}", heldout_on, heldout_off)

    comparison = {
        "seen_condition": seen_condition,
        "heldout_condition": test_cond,
        "seen_enabled": seen_on,
        "seen_disabled": seen_off,
        "heldout_enabled": heldout_on,
        "heldout_disabled": heldout_off,
        "custom_ablation": custom_ablation,
        "gradient_report": {
            k: {kk: float(vv) if isinstance(vv, (int, float, np.floating)) else vv for kk, vv in v.items()}
            for k, v in gradient_report.items()
        },
        "transition_gene_program": transition_gene_program,
        "auto_weight_diss_final": trainer_enabled.history["auto_weight_diss"][-1],
        "auto_weight_recon_final": trainer_enabled.history["auto_weight_recon"][-1],
        "direction_weight_final": float(trainer_enabled.current_direction_weight() if hasattr(trainer_enabled, "current_direction_weight") else trainer_enabled.history["direction_weight"][-1]),
    }
    with open(os.path.join(SAVE_DIR, "comparison_results_condition_specific.json"), "w") as f:
        json.dump(comparison, f, indent=2, default=str)

    # 简化版 Score Card：只基于 held-out ON
    log("\n" + "=" * 60)
    log("Score Card (held-out)")
    log("=" * 60)

    scores = []
    scores.append((
        "Heldout Pearson",
        _relative_metric_score("pearson_r", heldout_on["pearson_r"], heldout_off["pearson_r"]),
        heldout_on["pearson_r"],
    ))
    scores.append((
        "Heldout RMSE",
        _relative_metric_score("rmse", heldout_on["rmse"], heldout_off["rmse"]),
        heldout_on["rmse"],
    ))
    scores.append((
        "Heldout R2",
        _relative_metric_score("r2", heldout_on["r2"], heldout_off["r2"]),
        heldout_on["r2"],
    ))
    scores.append((
        "Heldout PCA Dist",
        _relative_metric_score("pca_dist", heldout_on["pca_dist"], heldout_off["pca_dist"]),
        heldout_on["pca_dist"],
    ))
    if not np.isnan(heldout_on["mmd"]):
        scores.append((
            "Heldout MMD",
            _relative_metric_score("mmd", heldout_on["mmd"], heldout_off["mmd"]),
            heldout_on["mmd"],
        ))
    if not np.isnan(heldout_on["e_dist"]):
        scores.append((
            "Heldout EDist",
            _relative_metric_score("e_dist", heldout_on["e_dist"], heldout_off["e_dist"]),
            heldout_on["e_dist"],
        ))
    scores.append(("Ranking Acc", np.clip(trainer_enabled.history["ranking_accuracy"][-1] * 100, 0, 100), trainer_enabled.history["ranking_accuracy"][-1]))
    enc_grad = gradient_report["encoder"]["grad_norm_diss_only"]
    scores.append(("Gradient Prop", 100 if enc_grad > 1e-10 else 0, enc_grad))

    print(f"\n{'Metric':20s} {'Score':>6s}  {'Raw Value':>10s}")
    print("-" * 55)
    for name, score, value in scores:
        bar = "█" * int(score / 5) + "░" * (20 - int(score / 5))
        print(f"{name:20s} {bar} {score:5.1f}  ({value:.4f})")

    overall_score = np.mean([s[1] for s in scores])
    print("=" * 55)
    print(f"{'Overall Score':20s} {'█' * int(overall_score / 5) + '░' * (20 - int(overall_score / 5))} {overall_score:5.1f}")

    if overall_score >= 90:
        grade = "A+ (Excellent)"
    elif overall_score >= 80:
        grade = "A (Good)"
    elif overall_score >= 70:
        grade = "B (Medium)"
    elif overall_score >= 60:
        grade = "C (Pass)"
    else:
        grade = "D (Needs Improvement)"
    print(f"\nFinal Grade: {grade}")

    log("\n" + "=" * 70)
    log("FlowBox Full Experiment Summary")
    log("=" * 70)
    log(f"Seen condition: {seen_condition}")
    log(f"Held-out condition: {test_cond}")
    log(f"Gradient flow check: {'PASS' if gradient_report['encoder']['grad_norm_diss_only'] > 1e-10 else 'FAIL'}")
    log(f"Final separation: {trainer_enabled.history['potential_separation'][-1]:.4f}")
    log(f"Final ranking acc: {trainer_enabled.history['ranking_accuracy'][-1]:.2%}")
    log(f"Held-out ON RMSE: {heldout_on['rmse']:.4f}")
    log(f"Held-out OFF RMSE: {heldout_off['rmse']:.4f}")
    log(f"Held-out RMSE improvement: {(heldout_off['rmse'] - heldout_on['rmse']) / (heldout_off['rmse'] + 1e-10) * 100:.1f}%")
    log(f"Seen ON RMSE: {seen_on['rmse']:.4f}")
    log(f"Seen OFF RMSE: {seen_off['rmse']:.4f}")
    log(f"Learned auto_weight_diss: {trainer_enabled.history['auto_weight_diss'][-1]:.4f}")
    log(f"Learned auto_weight_recon: {trainer_enabled.history['auto_weight_recon'][-1]:.4f}")
    if hasattr(trainer_enabled, "current_direction_weight_max"):
        log(f"Learned direction max: {trainer_enabled.current_direction_weight_max():.4f}")
    if hasattr(trainer_enabled, "current_endpoint_weight"):
        log(f"Learned endpoint weight: {trainer_enabled.current_endpoint_weight():.4f}")
    if hasattr(trainer_enabled, "current_gate_reg_weight"):
        log(f"Learned gate-reg weight: {trainer_enabled.current_gate_reg_weight():.5f}")
    if hasattr(trainer_enabled, "_dynamic_guidance_ratio_cap"):
        log(f"Dynamic guidance ratio cap: {trainer_enabled._dynamic_guidance_ratio_cap:.4f}")
    if hasattr(trainer_enabled, "_dynamic_release_threshold"):
        log(f"Dynamic release threshold: {trainer_enabled._dynamic_release_threshold:.4f}")
    if transition_gene_program is not None:
        log(f"Transition center t: {transition_gene_program['transition']['center_t']:.3f}")
        log(f"Top guidance genes: {', '.join(transition_gene_program['top_guidance_genes'][:8])}")
        log(f"Guidance-specific genes: {', '.join(transition_gene_program['guidance_specific_genes'][:8])}")
        artifacts = transition_gene_program.get('artifacts', {})
        if artifacts.get('png'):
            log(f"Transition overview plot: {artifacts.get('png')}")
        if artifacts.get('gene_timecourse_png'):
            log(f"Gene timecourse plot: {artifacts.get('gene_timecourse_png')}")
        if args.transition_full_outputs:
            ext_status = transition_gene_program.get('external_enrichment_status', {})
            if ext_status:
                log(f"External enrichment status: {ext_status.get('status', 'unknown')} ({ext_status.get('reason', '')})")
            repeat_stability = transition_gene_program.get('repeat_stability', {})
            if repeat_stability:
                log(f"Repeat stability mean Jaccard: {repeat_stability.get('mean_jaccard', float('nan')):.3f}")
                stable_text = ', '.join(repeat_stability.get('top_stable_genes', [])[:8])
                if stable_text:
                    log(f"Stable genes across subsets: {stable_text}")
    log(f"Saved to: {SAVE_DIR}")
    log("All done!")


elif MODE == "ablation_only":
    log("\n" + "=" * 60)
    log("Ablation Only Mode (condition-specific)")
    log("=" * 60)

    custom_ablation = run_condition_specific_ablation(
        train_ctrl=data_ctrl,
        train_pert=data_pert,
        cond_embeddings=cond_embeddings,
        condition_sampler=condition_sampler,
        train_index=train_index,
        test_index=test_index,
        heldout_condition=test_cond,
        seen_condition=seen_condition,
        gene_dim=gene_dim,
        cond_dim=cond_dim,
        n_repeats=args.n_ablation_repeats,
        num_iterations=CURRENT_EPOCHS,
        batch_size=args.batch_size,
        log_freq=args.ablation_log_freq,
        save_dir=os.path.join(SAVE_DIR, "custom_ablation"),
    )

    plot_custom_ablation_results(
        custom_ablation["results"],
        save_path=os.path.join(SAVE_DIR, "custom_ablation_barplot.png"),
    )
    log("Ablation complete!")


elif MODE == "viz_only":
    log("\n" + "=" * 60)
    log("Visualization Only Mode")
    log("=" * 60)

    model_demo = _make_model(
        gene_dim=gene_dim,
        latent_dim=128,
        condition_dim=cond_dim,
        hidden_dims=(128, 128),
        gamma=0.1,
        enable_dissipation=True,
        use_latent_bottleneck=True,
        direction_weight_max=args.direction_weight_max,
        max_guidance_ratio=args.max_guidance_ratio,
    )
    trainer_demo = _make_trainer(
        model=model_demo,
        warmup_steps=max(100, args.warmup_steps // 10),
        ema_decay=args.ema_decay,
        endpoint_alignment_weight=args.endpoint_alignment_weight,
        gate_reg_weight=args.gate_reg_weight,
        rollout_steps_train=args.rollout_steps_train,
        seed=42,
    )

    _trainer_train(
        trainer_demo,
        data_ctrl=data_ctrl,
        data_pert=data_pert,
        cond_embeddings=cond_embeddings,
        num_iterations=100,
        batch_size=128,
        log_freq=50,
        save_dir=os.path.join(SAVE_DIR, "viz_demo"),
        condition_sampler=condition_sampler,
    )

    try:
        plot_architecture_diagram(save_path=os.path.join(SAVE_DIR, "architecture.png"))
    except Exception as e:
        log(f"architecture skipped: {e}")

    try:
        plot_training_dynamics(
            trainer_demo.history,
            save_path=os.path.join(SAVE_DIR, "training_dynamics.png"),
        )
    except Exception as e:
        log(f"training dynamics skipped: {e}")

    try:
        safe_plot_trajectory_decomposition(
            trainer_demo,
            data_ctrl,
            data_pert=data_pert,
            save_path=os.path.join(SAVE_DIR, "trajectory_decomposition.png"),
            n_cells=5,
            n_steps=30,
            embed_method=args.trajectory_embed_method,
            projection_dims=args.trajectory_projection_dims,
            max_background=args.trajectory_max_background,
        )
    except Exception as e:
        log(f"trajectory decomposition skipped: {e}")

    try:
        safe_plot_trajectory_on_landscape(
            trainer_demo,
            data_ctrl,
            data_pert=data_pert,
            save_path=os.path.join(SAVE_DIR, "trajectory_landscape.png"),
            n_trajectories=6,
            n_steps=25,
        )
    except Exception as e:
        log(f"trajectory landscape skipped: {e}")

    try:
        plot_on_off_trajectory_compare_annotated(
            trainer_demo,
            trainer_demo,
            data_ctrl,
            save_path=os.path.join(SAVE_DIR, "trajectory_compare_annotated.png"),
            n_cells=80,
            n_steps=24,
        )
    except Exception as e:
        log(f"annotated trajectory compare skipped: {e}")

    log("Visualization generation complete!")


# ==========================================
# 可选：CellFlow baseline
# ==========================================
if args.use_cellflow and CELLFLOW_AVAILABLE and MODE == "full":
    log("\n" + "=" * 60)
    log("Additional: CellFlow baseline")
    log("=" * 60)

    try:
        from cellflow.model import CellFlow

        cf = CellFlow(adata_train, solver="otfm")
        cf.prepare_data(
            sample_rep="X_aligned",
            control_key="is_control",
            perturbation_covariates={"genetic_perturbation": ("gene_target_1", "gene_target_2")},
            perturbation_covariate_reps={"genetic_perturbation": "gene_embeddings"},
            sample_covariates=("logtime",),
            split_covariates=["timepoint"],
            max_combination_length=2,
            null_value=0.0,
        )

        cf.prepare_model(
            condition_mode="deterministic",
            regularization=0.0,
            pooling="attention_token",
            layers_before_pool={
                "genetic_perturbation": {"layer_type": "mlp", "dims": [512, 512], "dropout_rate": 0.1},
                "logtime": {"layer_type": "mlp", "dims": [512, 512], "dropout_rate": 0.1},
            },
            layers_after_pool={"layer_type": "mlp", "dims": [1024, 1024], "dropout_rate": 0.1},
            condition_embedding_dim=256,
            cond_output_dropout=0.1,
            optimizer=optax.chain(
                optax.clip_by_global_norm(1.0),
                optax.adamw(learning_rate=2e-4, weight_decay=1e-4),
            ),
            conditioning="concatenation",
        )

        cf.train(
            num_iterations=args.cellflow_epochs,
            batch_size=256,
            valid_freq=max(1, args.cellflow_epochs // 5),
        )
        log("CellFlow baseline finished.")
    except Exception as e:
        log(f"CellFlow baseline FAIL: {e}")

log("\n" + "=" * 70)
log("All done!")
log("=" * 70)
