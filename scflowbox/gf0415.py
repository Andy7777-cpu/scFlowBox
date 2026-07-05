# -*- coding: utf-8 -*-
"""
FlowBox: Guided Flow Matching with Adaptive Loss Weighting
==========================================================

这版完整保留了：
1. FlowBox 主模型
2. 自适应训练器（替代手工 lambda_diss / lambda_recon / lambda_w）
3. Gradient flow check
4. AblationExperiment
5. 全部可视化函数（原 10 个）
6. GuidedCellFlow 接口
7. run_full_flowbox_pipeline

核心改动：
- L_total = L_fm_norm + a(t)*[exp(-s_d)*L_diss_norm + s_d] + a(t)*[exp(-s_r)*L_recon_norm + s_r]
- 其中 s_d, s_r 为可学习 log-variance
- L_fm 作为主任务 anchor，不再手工调 lambda
- direction_weight 改成 w_max * sigmoid(raw_w)，并从极小值缓启动
"""

# ===== NumPy / JAX 兼容补丁 =====
import numpy as np
def _to_scalar(x):
    arr = np.asarray(x)
    return float(arr.reshape(-1)[0])
import copy


def _raw_to_direction_weight_np(raw, max_abs):
    raw = np.asarray(raw, dtype=np.float32)
    return max_abs / (1.0 + np.exp(-raw))


def _direction_weight_to_raw_np(w, max_abs):
    max_abs = max(float(max_abs), 1e-6)
    p = np.clip(np.asarray(w, dtype=np.float32) / max_abs, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).astype(np.float32)

def _prepare_plot_params(trainer):
    """
    兼容两种参数命名：
    1) 老版本: direction_weight   (已经是实际 w)
    2) 新版本: raw_direction_weight (经过 sigmoid 后才得到实际 w)

    这个函数为可视化阶段补齐缺失的那个名字，避免 Flax 报 ScopeParamNotFoundError。
    """
    params = trainer._params
    if hasattr(params, "unfreeze"):
        params = params.unfreeze()
    else:
        params = copy.deepcopy(dict(params))

    max_abs = float(getattr(trainer.model, "direction_weight_max", 3.0))

    has_raw = "raw_direction_weight" in params
    has_w = "direction_weight" in params

    # 老参数 -> 补 raw 参数
    if (not has_raw) and has_w:
        w = float(np.asarray(params["direction_weight"]).reshape(-1)[0])
        raw = _direction_weight_to_raw_np(w, max_abs)
        params["raw_direction_weight"] = jnp.asarray([raw], dtype=jnp.float32)

    # 新参数 -> 补实际 w
    if (not has_w) and has_raw:
        raw = float(np.asarray(params["raw_direction_weight"]).reshape(-1)[0])
        w = _raw_to_direction_weight_np(raw, max_abs).astype(np.float32)
        params["direction_weight"] = jnp.asarray([w], dtype=jnp.float32)

    return params


def _current_direction_weight_robust(trainer):
    """
    优先从 history 读最终学到的 direction weight；
    如果没有，再从 params 里兼容读取。
    """
    try:
        if hasattr(trainer, "history") and "direction_weight" in trainer.history and len(trainer.history["direction_weight"]) > 0:
            return float(trainer.history["direction_weight"][-1])
    except Exception:
        pass

    params = _prepare_plot_params(trainer)

    if "direction_weight" in params:
        return float(np.asarray(params["direction_weight"]).reshape(-1)[0])

    if "raw_direction_weight" in params:
        raw = float(np.asarray(params["raw_direction_weight"]).reshape(-1)[0])
        max_abs = float(getattr(trainer.model, "direction_weight_max", 3.0))
        return float(_raw_to_direction_weight_np(raw, max_abs))

    return 0.0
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
# ===== 补丁结束 =====

import functools
import itertools
import os


def _sanitize_thread_env():
    val = os.environ.get('OMP_NUM_THREADS', '').strip()
    if not val.isdigit() or int(val) <= 0:
        os.environ['OMP_NUM_THREADS'] = '8'


_sanitize_thread_env()
import json
import pickle
import re
import time as time_module
from typing import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import flax.linen as nn
import flax
import anndata as ad
import optax
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap
import matplotlib.animation as animation
from scipy.stats import ttest_ind, hypergeom
from scipy.io import savemat

# CellFlow imports
try:
    from cellflow.networks import _velocity_field
    from cellflow.model import CellFlow
    from cellflow.data._datamanager import DataManager
    from cellflow.training._trainer import CellFlowTrainer
    from cellflow.solvers import _genot, _otfm
    from cellflow.utils import match_linear
    from cellflow.metrics import compute_e_distance
    CELLFLOW_AVAILABLE = True
except ImportError:
    CELLFLOW_AVAILABLE = False
    print("CellFlow not available, using standalone mode")

try:
    from cellflow.networks import ConditionEncoder
except ImportError:
    try:
        ConditionEncoder = _velocity_field.ConditionEncoder
    except Exception:
        ConditionEncoder = None


# =========================================================================
# 统一配色方案
# =========================================================================
FLOWBOX_CMAP = LinearSegmentedColormap.from_list(
    'flowbox',
    [(0.0, '#2196F3'),
     (0.3, '#4CAF50'),
     (0.5, '#FFEB3B'),
     (0.7, '#FF9800'),
     (1.0, '#F44336')],
    N=256
)

# =========================================================================
# 可视化采样上限
# =========================================================================
VIZ_MAX_POINTS = 2000
VIZ_MAX_PRED = 500


def _subsample(arr, max_n, rng_seed=42):
    if len(arr) <= max_n:
        return arr
    rng = np.random.RandomState(rng_seed)
    idx = rng.choice(len(arr), max_n, replace=False)
    idx.sort()
    return arr[idx]


HEALTH_COLOR = '#2196F3'
DISEASE_COLOR = '#F44336'
ENABLED_COLOR = '#4CAF50'
DISABLED_COLOR = '#9E9E9E'


# =========================================================================
# Helper
# =========================================================================
def _get_model_params(trainer_or_params):
    """
    兼容：
    - 老版: trainer._params = model params
    - 新版: trainer._params = {"model": ..., "aux": ...}
    """
    if isinstance(trainer_or_params, dict):
        if "model" in trainer_or_params:
            return trainer_or_params["model"]
        return trainer_or_params

    params = trainer_or_params._params
    if isinstance(params, dict) and "model" in params:
        return params["model"]
    return params


def _get_direction_weight_from_params(model, params):
    model_params = _get_model_params(params)
    raw = float(np.array(model_params["raw_direction_weight"][0]))
    return float(_raw_to_direction_weight_np(raw, model.direction_weight_max))


# =========================================================================
# Module 1: 时间嵌入

# =========================================================================
# Module 1: 时间嵌入与上下文编码
# =========================================================================
class SineTimeEmbedding(nn.Module):
    dim: int = 256
    max_period: int = 10000

    @nn.compact
    def __call__(self, t):
        t = jnp.asarray(t, dtype=jnp.float32)
        if t.ndim == 0:
            t = t[None]
        elif t.ndim == 2 and t.shape[1] == 1:
            t = t.squeeze(1)

        half = self.dim // 2
        freqs = jnp.exp(
            -jnp.log(self.max_period) *
            jnp.arange(0, half, dtype=jnp.float32) / max(half, 1)
        )
        args = t[..., None] * freqs[None, :]
        emb = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)
        if emb.shape[-1] < self.dim:
            emb = jnp.pad(emb, [(0, 0), (0, self.dim - emb.shape[-1])])
        return emb


def compute_time_embedding(t, dim=256, max_period=10000):
    t = jnp.asarray(t, dtype=jnp.float32)
    if t.ndim == 0:
        t = t[None]
    elif t.ndim == 2 and t.shape[1] == 1:
        t = t.squeeze(1)

    half = dim // 2
    freqs = jnp.exp(
        -jnp.log(max_period) *
        jnp.arange(0, half, dtype=jnp.float32) / max(half, 1)
    )
    args = t[..., None] * freqs[None, :]
    emb = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)
    if emb.shape[-1] < dim:
        emb = jnp.pad(emb, [(0, 0), (0, dim - emb.shape[-1])])
    return emb


class ContextProjector(nn.Module):
    out_dim: int
    hidden_dim: int = 256
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, cond_emb, t_emb, training=False):
        cond_emb = jnp.asarray(cond_emb, dtype=jnp.float32)
        t_emb = jnp.asarray(t_emb, dtype=jnp.float32)
        h = jnp.concatenate([cond_emb, t_emb], axis=-1)
        h = nn.Dense(self.hidden_dim)(h)
        h = nn.LayerNorm()(h)
        h = nn.gelu(h)
        if training:
            h = nn.Dropout(self.dropout_rate, deterministic=False)(h)
        h = nn.Dense(self.out_dim)(h)
        return h


# =========================================================================
# Module 2: Gene / Module Tokenizer
# =========================================================================
class GeneModuleTokenizer(nn.Module):
    gene_dim: int
    n_tokens: int = 16
    token_dim: int = 64
    hidden_dim: int = 256
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, x, training=False, return_aux=False):
        x = jnp.asarray(x, dtype=jnp.float32)
        if x.ndim == 1:
            x = x[None, :]

        module_logits = self.param(
            'module_logits',
            nn.initializers.normal(0.02),
            (self.gene_dim, self.n_tokens)
        )
        module_assign = nn.softmax(module_logits, axis=-1)
        pooled = jnp.einsum('bg,gt->bt', x, module_assign)

        dense_proj = nn.Dense(self.n_tokens * self.token_dim, name='dense_token_proj')(x)
        dense_proj = dense_proj.reshape(x.shape[0], self.n_tokens, self.token_dim)

        scale = self.param('pooled_scale', nn.initializers.ones, (self.n_tokens, self.token_dim))
        token_embed = self.param('token_embed', nn.initializers.normal(0.02), (self.n_tokens, self.token_dim))

        tokens = dense_proj + pooled[..., None] * scale[None, :, :] + token_embed[None, :, :]
        tokens = nn.LayerNorm()(tokens)

        h = nn.Dense(self.hidden_dim)(tokens)
        h = nn.gelu(h)
        if training:
            h = nn.Dropout(self.dropout_rate, deterministic=False)(h)
        tokens = nn.Dense(self.token_dim)(h) + tokens
        tokens = nn.LayerNorm()(tokens)

        if return_aux:
            return tokens, {
                'module_assign': module_assign,
                'pooled_tokens': pooled,
            }
        return tokens


# =========================================================================
# Module 3: Token Mixer Blocks and Flow Backbone
# =========================================================================
class TokenFiLMMixerBlock(nn.Module):
    token_dim: int
    num_heads: int = 4
    mlp_ratio: int = 4
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, tokens, context, training=False):
        context = jnp.asarray(context, dtype=jnp.float32)

        ctx = nn.Dense(self.token_dim * 4, name='ctx_proj')(nn.gelu(context))
        scale1, shift1, scale2, shift2 = jnp.split(ctx, 4, axis=-1)

        h = nn.LayerNorm()(tokens)
        h = h * (1.0 + scale1[:, None, :]) + shift1[:, None, :]
        h = nn.SelfAttention(
            num_heads=self.num_heads,
            qkv_features=self.token_dim,
            out_features=self.token_dim,
            name='self_attn'
        )(h)
        if training:
            h = nn.Dropout(self.dropout_rate, deterministic=False)(h)
        tokens = (tokens + h) / jnp.sqrt(2.0)

        h2 = nn.LayerNorm()(tokens)
        h2 = h2 * (1.0 + scale2[:, None, :]) + shift2[:, None, :]
        h2 = nn.Dense(self.token_dim * self.mlp_ratio, name='mlp_fc1')(h2)
        h2 = nn.gelu(h2)
        if training:
            h2 = nn.Dropout(self.dropout_rate, deterministic=False)(h2)
        h2 = nn.Dense(self.token_dim, name='mlp_fc2')(h2)
        if training:
            h2 = nn.Dropout(self.dropout_rate, deterministic=False)(h2)
        tokens = (tokens + h2) / jnp.sqrt(2.0)
        return tokens


class MultiScaleConditionalFlowBackbone(nn.Module):
    token_dim: int
    num_layers: int = 6
    num_heads: int = 4
    num_scales: int = 3
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, tokens, context, training=False):
        h = tokens
        collected = []
        collect_points = sorted(set([
            max(0, self.num_layers // 3 - 1),
            max(0, (2 * self.num_layers) // 3 - 1),
            self.num_layers - 1,
        ]))

        for i in range(self.num_layers):
            h = TokenFiLMMixerBlock(
                token_dim=self.token_dim,
                num_heads=self.num_heads,
                dropout_rate=self.dropout_rate,
                name=f'flow_block_{i}'
            )(h, context, training=training)
            if i in collect_points:
                collected.append(h)

        while len(collected) < self.num_scales:
            collected.append(h)
        collected = collected[:self.num_scales]

        scale_vels = []
        for i, state in enumerate(collected):
            vel = nn.Dense(self.token_dim, name=f'scale_head_{i}')(nn.LayerNorm()(state))
            scale_vels.append(vel)

        scale_logits = nn.Dense(self.num_scales, name='scale_gate_fc1')(nn.gelu(context))
        scale_weights = nn.softmax(scale_logits, axis=-1)

        v_base = jnp.zeros_like(scale_vels[0])
        for i, vel in enumerate(scale_vels):
            v_base = v_base + scale_weights[:, i][:, None, None] * vel

        return v_base, {
            'scale_weights': scale_weights,
            'scale_vels': scale_vels,
            'final_tokens': h,
            'collected_tokens': collected,
        }


# =========================================================================
# Module 4: Potential Field and Guidance Gate
# =========================================================================
class PotentialFieldNetwork(nn.Module):
    token_dim: int
    num_layers: int = 3
    num_heads: int = 4
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, tokens, context, training=False, return_aux=False):
        h = tokens
        for i in range(self.num_layers):
            h = TokenFiLMMixerBlock(
                token_dim=self.token_dim,
                num_heads=self.num_heads,
                dropout_rate=self.dropout_rate,
                name=f'potential_block_{i}'
            )(h, context, training=training)

        token_energy = nn.Dense(1, name='token_energy')(nn.LayerNorm()(h)).squeeze(-1)
        token_energy = nn.softplus(token_energy)
        phi = jnp.mean(token_energy, axis=1)

        if return_aux:
            return phi, {
                'token_energy': token_energy,
                'potential_tokens': h,
            }
        return phi


class GuidanceGateNetwork(nn.Module):
    token_dim: int
    hidden_dim: int = 128
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, tokens, context, training=False, return_aux=False):
        ctx = nn.Dense(self.token_dim, name='ctx_fc')(nn.gelu(context))
        h = nn.LayerNorm()(tokens)
        h = h + ctx[:, None, :]
        h = nn.Dense(self.hidden_dim, name='gate_fc1')(h)
        h = nn.gelu(h)
        if training:
            h = nn.Dropout(self.dropout_rate, deterministic=False)(h)
        # gate_logits = nn.Dense(self.token_dim, name='gate_fc2')(h)
        gate_logits = nn.Dense(
            self.token_dim,
            name='gate_fc2',
            bias_init=nn.initializers.constant(-1.0)
        )(h)
        gate = nn.sigmoid(gate_logits)
        gate_score = jnp.mean(gate, axis=(1, 2))
        if return_aux:
            return gate, {
                'gate_logits': gate_logits,
                'gate_score': gate_score,
            }
        return gate


# =========================================================================
# Module 5: Decoders and Attribution Head
# =========================================================================
class MultiBranchTokenDecoder(nn.Module):
    gene_dim: int
    n_tokens: int
    token_dim: int
    hidden_dims: Sequence[int] = (512, 1024)
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, token_velocity, context, training=False, return_aux=False):
        basis = self.param(
            'token_to_gene_basis',
            nn.initializers.normal(0.02),
            (self.n_tokens, self.token_dim, self.gene_dim)
        )
        direct = jnp.einsum('btd,tdg->bg', token_velocity, basis)

        flat = token_velocity.reshape(token_velocity.shape[0], self.n_tokens * self.token_dim)
        flat = jnp.concatenate([flat, context], axis=-1)
        h = flat
        for i, dim in enumerate(self.hidden_dims):
            h = nn.Dense(dim, name=f'dec_fc_{i}')(h)
            h = nn.LayerNorm()(h)
            h = nn.gelu(h)
            if training:
                h = nn.Dropout(self.dropout_rate, deterministic=False)(h)
        residual = nn.Dense(self.gene_dim, name='dec_out')(h)
        out = direct + 0.5 * residual

        if return_aux:
            return out, {
                'direct_gene': direct,
                'residual_gene': residual,
                'basis': basis,
            }
        return out


class TransitionAttributionHead(nn.Module):
    gene_dim: int

    @nn.compact
    def __call__(self, v_total_gene, v_base_gene, v_guidance_gene, gate, phi):
        denom = jnp.abs(v_total_gene) + 1e-6
        attribution_gene = jnp.abs(v_guidance_gene) / denom
        attribution_score = jnp.mean(attribution_gene, axis=-1)
        transition_score = (
            jnp.linalg.norm(v_guidance_gene, axis=-1) /
            (jnp.linalg.norm(v_total_gene, axis=-1) + 1e-6)
        ) * jnp.mean(gate, axis=(1, 2))
        return {
            'attribution_gene': attribution_gene,
            'attribution_score': attribution_score,
            'transition_score': transition_score,
            'phi_mean': phi,
        }


# =========================================================================
# Module 6: FlowBox Model (MCFB + PGOA)
# =========================================================================
class FlowBoxModel(nn.Module):
    """
    FlowBox-X
    ----------
    1) Multi-Scale Conditional Flow Backbone (MCFB)
       - token / module latent representation
       - token mixer based base flow
    2) Potential-Gated OOD Alignment (PGOA)
       - tokenized potential field
       - state-time-condition gated guidance injection
       - endpoint alignment handled in trainer
    """
    gene_dim: int = 2000
    latent_dim: int = 256
    condition_dim: int = 256

    n_tokens: int = 16
    token_dim: int = 64
    num_flow_layers: int = 6
    num_potential_layers: int = 3
    num_heads: int = 4
    num_scales: int = 3

    hidden_dims: Sequence[int] = (512, 512)
    encoder_hidden: Sequence[int] = (1024, 512)
    decoder_hidden: Sequence[int] = (512, 1024)
    time_embed_dim: int = 256
    dropout_rate: float = 0.1

    gamma: float = 0.1
    enable_dissipation: bool = True
    use_latent_bottleneck: bool = False
    direction_weight_max: float = 3.0
    max_guidance_ratio: float = 0.35
    cond_dropout_rate: float = 0.0

    def setup(self):
        self.time_embedding = SineTimeEmbedding(dim=self.time_embed_dim)
        self.context_projector = ContextProjector(
            out_dim=self.token_dim,
            hidden_dim=max(self.token_dim * 2, 128),
            dropout_rate=self.dropout_rate,
        )
        self.tokenizer = GeneModuleTokenizer(
            gene_dim=self.gene_dim,
            n_tokens=self.n_tokens,
            token_dim=self.token_dim,
            hidden_dim=max(self.encoder_hidden[0] // 2, self.token_dim * 2),
            dropout_rate=self.dropout_rate,
        )
        self.encoder_blocks = [
            TokenFiLMMixerBlock(
                token_dim=self.token_dim,
                num_heads=self.num_heads,
                dropout_rate=self.dropout_rate,
                name=f'encoder_block_{i}'
            ) for i in range(2)
        ]
        self.flow_backbone = MultiScaleConditionalFlowBackbone(
            token_dim=self.token_dim,
            num_layers=self.num_flow_layers,
            num_heads=self.num_heads,
            num_scales=self.num_scales,
            dropout_rate=self.dropout_rate,
        )
        self.potential_net = PotentialFieldNetwork(
            token_dim=self.token_dim,
            num_layers=self.num_potential_layers,
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
        )
        self.gate_net = GuidanceGateNetwork(
            token_dim=self.token_dim,
            hidden_dim=max(self.token_dim * 2, 128),
            dropout_rate=self.dropout_rate,
        )
        self.grad_proj = nn.Dense(self.token_dim, name='grad_proj')
        self.output_refiner = TokenFiLMMixerBlock(
            token_dim=self.token_dim,
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
            name='output_refiner'
        )
        self.decoder = MultiBranchTokenDecoder(
            gene_dim=self.gene_dim,
            n_tokens=self.n_tokens,
            token_dim=self.token_dim,
            hidden_dims=self.decoder_hidden,
            dropout_rate=self.dropout_rate,
        )
        self.attr_head = TransitionAttributionHead(gene_dim=self.gene_dim)
        self.compat_z_to_tokens = nn.Dense(self.n_tokens * self.token_dim, name='compat_z_to_tokens')
        self.raw_direction_weight = self.param(
            'raw_direction_weight',
            lambda rng, shape: jnp.full(shape, -4.0, dtype=jnp.float32),
            (1,)
        )

    def direction_weight_value(self):
        return self.direction_weight_max * nn.sigmoid(self.raw_direction_weight[0])

    def _maybe_dropout_cond(self, cond_emb, training=False):
        if (not training) or self.cond_dropout_rate <= 0.0:
            return cond_emb
        keep = self.make_rng('dropout')
        mask = jax.random.bernoulli(keep, 1.0 - self.cond_dropout_rate, cond_emb.shape)
        return cond_emb * mask.astype(cond_emb.dtype)

    def tokenize(self, x, training=False, return_aux=False):
        return self.tokenizer(x, training=training, return_aux=return_aux)

    def encode_tokens(self, x, t=None, cond_emb=None, training=False, return_aux=False):
        if x.ndim == 1:
            x = x[None, :]
        batch_size = x.shape[0]
        if t is None:
            t = jnp.zeros((batch_size,), dtype=jnp.float32)
        if cond_emb is None:
            cond_emb = jnp.zeros((batch_size, self.condition_dim), dtype=jnp.float32)
        if cond_emb.ndim == 1:
            cond_emb = cond_emb[None, :]
        if cond_emb.shape[0] != batch_size:
            cond_emb = jnp.broadcast_to(cond_emb[:1], (batch_size, cond_emb.shape[-1]))

        cond_emb = self._maybe_dropout_cond(cond_emb, training=training)
        t_emb = self.time_embedding(t)
        context = self.context_projector(cond_emb, t_emb, training=training)
        tokens, token_aux = self.tokenizer(x, training=training, return_aux=True)
        h = tokens
        for block in self.encoder_blocks:
            h = block(h, context, training=training)
        z = jnp.mean(h, axis=1)
        if return_aux:
            return h, z, context, t_emb, token_aux
        return h

    def encode(self, x, training=False):
        tokens, z, _, _, _ = self.encode_tokens(x, training=training, return_aux=True)
        return z

    def decode(self, z, training=False):
        z = jnp.asarray(z, dtype=jnp.float32)
        if z.ndim == 1:
            z = z[None, :]
        tokens = self.compat_z_to_tokens(z).reshape(z.shape[0], self.n_tokens, self.token_dim)
        context = jnp.zeros((z.shape[0], self.token_dim), dtype=jnp.float32)
        return self.decoder(tokens, context, training=training)

    def compute_potential(self, z, t_emb, training=False):
        z = jnp.asarray(z, dtype=jnp.float32)
        if z.ndim == 1:
            z = z[None, :]
        if t_emb.ndim == 1:
            t_emb = t_emb[None, :]
        context = nn.Dense(self.token_dim, name='compat_potential_ctx')(t_emb)
        tokens = self.compat_z_to_tokens(z).reshape(z.shape[0], self.n_tokens, self.token_dim)
        return self.potential_net(tokens, context, training=training)

    def potential_from_input(self, x, t, cond_emb, training=False):
        tokens, _, context, _, _ = self.encode_tokens(x, t, cond_emb, training=training, return_aux=True)
        return self.potential_net(tokens, context, training=training)

    def _phi_from_tokens_single(self, tokens_single, context_single):
        phi_val = self.potential_net(tokens_single[None, ...], context_single[None, ...], training=False)
        return jnp.squeeze(phi_val)

    def __call__(self, x, t, cond_emb, training=False, return_components=False):
        if x.ndim == 1:
            x = x[None, :]
        if t.ndim == 0:
            t = t[None]
        elif t.ndim == 2 and t.shape[1] == 1:
            t = t.squeeze(1)
        batch_size = x.shape[0]
        if cond_emb.ndim == 1:
            cond_emb = cond_emb[None, :]
        if cond_emb.shape[0] != batch_size:
            cond_emb = jnp.broadcast_to(cond_emb[:1], (batch_size, cond_emb.shape[-1]))

        tokens, z, context, t_emb, token_aux = self.encode_tokens(
            x, t=t, cond_emb=cond_emb, training=training, return_aux=True
        )
        v_base_tokens, backbone_aux = self.flow_backbone(tokens, context, training=training)
        direction_weight = self.direction_weight_value()

        if self.enable_dissipation:
            phi, potential_aux = self.potential_net(tokens, context, training=training, return_aux=True)
            grad_fn = jax.vmap(jax.grad(self._phi_from_tokens_single, argnums=0))
            grad_phi_tokens_raw = grad_fn(tokens, context)
            grad_phi_tokens = self.grad_proj(grad_phi_tokens_raw)
            gate, gate_aux = self.gate_net(tokens, context, training=training, return_aux=True)
            guided_delta_tokens = direction_weight * gate * grad_phi_tokens
            base_norm = jnp.linalg.norm(v_base_tokens.reshape(batch_size, -1), axis=-1, keepdims=True)
            guide_norm = jnp.linalg.norm(guided_delta_tokens.reshape(batch_size, -1), axis=-1, keepdims=True)
            max_guide_norm = self.max_guidance_ratio * (base_norm + 1e-6)
            clip_scale = jnp.minimum(1.0, max_guide_norm / (guide_norm + 1e-6))
            guided_delta_tokens = guided_delta_tokens * clip_scale[:, None, :]
            v_guided_tokens = v_base_tokens + guided_delta_tokens
        else:
            phi = jnp.zeros((batch_size,), dtype=jnp.float32)
            potential_aux = {'token_energy': jnp.zeros((batch_size, self.n_tokens), dtype=jnp.float32)}
            grad_phi_tokens_raw = jnp.zeros_like(tokens)
            grad_phi_tokens = jnp.zeros_like(tokens)
            gate = jnp.zeros_like(tokens)
            gate_aux = {'gate_score': jnp.zeros((batch_size,), dtype=jnp.float32)}
            clip_scale = jnp.ones((batch_size, 1), dtype=jnp.float32)
            guided_delta_tokens = jnp.zeros_like(tokens)
            v_guided_tokens = v_base_tokens

        v_base_refined = self.output_refiner(v_base_tokens, context, training=training)
        v_guided_refined = self.output_refiner(v_guided_tokens, context, training=training)

        v_base_gene, base_dec_aux = self.decoder(v_base_refined, context, training=training, return_aux=True)
        v_gene, guided_dec_aux = self.decoder(v_guided_refined, context, training=training, return_aux=True)
        v_guidance_gene = v_gene - v_base_gene

        guidance_ratio = jnp.linalg.norm(v_guidance_gene, axis=-1) / (jnp.linalg.norm(v_gene, axis=-1) + 1e-8)
        attr = self.attr_head(v_gene, v_base_gene, v_guidance_gene, gate, phi)

        if return_components:
            components = {
                'z': z,
                'tokens': tokens,
                'module_assign': token_aux.get('module_assign'),
                'v_base': jnp.mean(v_base_tokens, axis=1),
                'v_guided': jnp.mean(v_guided_tokens, axis=1),
                'v_base_tokens': v_base_tokens,
                'v_guided_tokens': v_guided_tokens,
                'guided_delta_tokens': guided_delta_tokens,
                'phi': phi,
                'token_phi': potential_aux.get('token_energy'),
                'grad_phi': jnp.mean(grad_phi_tokens, axis=1),
                'grad_phi_tokens': grad_phi_tokens,
                'grad_phi_raw': jnp.mean(grad_phi_tokens_raw, axis=1),
                'guidance_gate': gate,
                'gate_mean': gate_aux.get('gate_score'),
                'clip_scale_mean': jnp.mean(clip_scale),
                't_emb': t_emb,
                'context': context,
                'direction_weight': direction_weight,
                'scale_weights': backbone_aux.get('scale_weights'),
                'v_attended': jnp.mean(v_guided_refined, axis=1),
                'v_base_attended': jnp.mean(v_base_refined, axis=1),
                'v_base_gene': v_base_gene,
                'v_guidance_gene': v_guidance_gene,
                'guidance_ratio': guidance_ratio,
                'attribution_gene': attr['attribution_gene'],
                'attribution_score': attr['attribution_score'],
                'transition_score': attr['transition_score'],
                'decoder_base_direct': base_dec_aux.get('direct_gene'),
                'decoder_guided_direct': guided_dec_aux.get('direct_gene'),
            }
            return v_gene, components
        return v_gene


# =========================================================================
# Module 7: Trainer with Endpoint Alignment and OOD-Oriented Guidance
# =========================================================================
@dataclass
class EmaState:
    fm: float = 1.0
    diss: float = 1.0
    recon: float = 1.0


class FlowBoxTrainer:
    def __init__(
        self,
        model: FlowBoxModel,
        learning_rate: float = 2e-4,
        weight_decay: float = 1e-4,
        lambda_dissipation: float = None,
        lambda_reconstruction: float = None,
        lambda_w: float = None,
        ranking_margin: float = 1.0,
        gamma: float = 0.1,
        endpoint_alignment_weight: float = 0.25,
        gate_reg_weight: float = 0.02,
        rollout_steps_train: int = 6,
        warmup_steps: int = 4000,
        ema_decay: float = 0.99,
        seed: int = 42,
    ):
        self.model = model
        self.lr = learning_rate
        self.wd = weight_decay
        self.margin = ranking_margin
        self.gamma = gamma
        self.endpoint_alignment_weight = endpoint_alignment_weight
        self.gate_reg_weight = gate_reg_weight
        self.rollout_steps_train = max(2, int(rollout_steps_train))
        self.seed = seed
        self.warmup_steps = max(1, warmup_steps)
        self.ema_decay = ema_decay

        self.history = {
            # main losses
            'loss_total': [],
            'loss_fm': [],
            'loss_fm_norm': [],
            'loss_diss_raw': [],
            'loss_recon_raw': [],
            'loss_diss_norm': [],
            'loss_recon_norm': [],
            'loss_diss_weighted': [],
            'loss_recon_weighted': [],
            'loss_w_penalty': [],

            # backward-compatible aliases
            'loss_dissipation': [],
            'loss_reconstruction': [],
            'loss_dissipation_norm': [],
            'loss_reconstruction_norm': [],

            # optimization / gradients
            'ranking_accuracy': [],
            'grad_norm_encoder': [],
            'grad_norm_dissipation': [],
            'grad_norm_total': [],
            'grad_norm_direction_weight': [],
            'grad_norm_decoder': [],

            # potential / direction
            'potential_separation': [],
            'phi_ctrl_mean': [],
            'phi_pert_mean': [],
            'potential_ctrl_mean': [],
            'potential_pert_mean': [],
            'compactness': [],
            'learned_direction': [],
            'direction_weight': [],

            # adaptive weights
            'auto_weight_diss': [],
            'auto_weight_recon': [],
            'log_var_diss': [],
            'log_var_recon': [],
            'aux_warmup': [],
            'endpoint_alignment': [],
            'gate_mean': [],
            'guidance_ratio_mean': [],
            'clip_scale_mean': [],

            # transition / attribution
            'transition_score': [],
            'attribution_score': [],

            # adaptive trainer-specific traces
            'learned_endpoint_weight': [],
            'learned_gate_reg_weight': [],
            'learned_direction_weight_max': [],
            'dynamic_guidance_ratio_cap': [],
            'dynamic_release_threshold': [],
            'potential_compactness': [],
        }

        self._initialized = False
        self._params = None
        self._opt_state = None
        self._rng = jax.random.PRNGKey(seed)
        self._ema_state = EmaState()

    def _make_param_tree(self, model_params):
        return {
            'model': model_params,
            'aux': {
                'log_var_diss': jnp.array(0.0, dtype=jnp.float32),
                'log_var_recon': jnp.array(0.0, dtype=jnp.float32),
            }
        }

    def current_direction_weight(self):
        return _get_direction_weight_from_params(self.model, self._params)

    def init_model(self, sample_x, sample_cond):
        print("[DEBUG GF0415.init_model] sample_x shape:", getattr(sample_x, "shape", None), "type:", type(sample_x))
        print("[DEBUG GF0415.init_model] sample_cond shape:", getattr(sample_cond, "shape", None), "type:", type(sample_cond))
        self._rng, init_rng, dropout_rng = jax.random.split(self._rng, 3)
        batch_size = sample_x.shape[0]
        sample_t = jnp.zeros((batch_size,), dtype=jnp.float32)
        variables = self.model.init(
            {'params': init_rng, 'dropout': dropout_rng},
            sample_x, sample_t, sample_cond,
            training=False
        )
        model_params = variables['params']
        self._params = self._make_param_tree(model_params)

        flat_params = flax.traverse_util.flatten_dict(self._params)
        flat_labels = {}
        for path in flat_params.keys():
            path_str = '/'.join(str(p) for p in path)
            if 'aux/log_var' in path_str:
                flat_labels[path] = 'aux'
            elif 'model/potential_net' in path_str or 'model/grad_proj' in path_str:
                flat_labels[path] = 'potential'
            elif 'model/gate_net' in path_str:
                flat_labels[path] = 'gate'
            elif 'model/tokenizer' in path_str or 'model/encoder_block' in path_str:
                flat_labels[path] = 'encoder'
            else:
                flat_labels[path] = 'default'
        label_tree = flax.traverse_util.unflatten_dict(flat_labels)

        self._optimizer = optax.multi_transform(
            {
                'aux': optax.chain(optax.clip_by_global_norm(1.0), optax.adam(self.lr)),
                'potential': optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(self.lr * 1.8, weight_decay=self.wd)),
                'gate': optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(self.lr * 1.5, weight_decay=self.wd)),
                'encoder': optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(self.lr * 1.2, weight_decay=self.wd)),
                'default': optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(self.lr, weight_decay=self.wd)),
            },
            label_tree
        )
        self._opt_state = self._optimizer.init(self._params)
        self._initialized = True
        n_params = sum(x.size for x in jax.tree_util.tree_leaves(self._params))
        print(f"Model initialized, total params: {n_params:,}")
        print("MCFB + PGOA training")
        print(f"Direction weight bounded by sigmoid, max={self.model.direction_weight_max}, init~{float(self.model.direction_weight_max / (1.0 + np.exp(4.0))):.4f}")
        return self._params

    def _flow_matching_loss(self, params, x_0, x_1, t, cond_emb, rng):
        t_expand = t[:, None]
        x_t = (1.0 - t_expand) * x_0 + t_expand * x_1
        v_target = x_1 - x_0
        v_pred = self.model.apply(
            {'params': params['model']},
            x_t, t, cond_emb,
            training=True,
            rngs={'dropout': rng}
        )
        return jnp.mean(jnp.mean((v_pred - v_target) ** 2, axis=-1))

    def _endpoint_alignment_loss(self, params, x_0, x_1, cond_emb, rng):
        x = x_0
        dt = 1.0 / float(self.rollout_steps_train)
        for i in range(self.rollout_steps_train):
            t = jnp.full((x.shape[0],), i * dt, dtype=jnp.float32)
            rng, step_rng = jax.random.split(rng)
            v = self.model.apply(
                {'params': params['model']},
                x, t, cond_emb,
                training=True,
                rngs={'dropout': step_rng}
            )
            x = x + dt * v
        return jnp.mean(jnp.mean((x - x_1) ** 2, axis=-1))

    def _dissipation_contrastive_loss(self, params, x_ctrl, x_pert, t, cond_emb, rng):
        phi_ctrl = self.model.apply(
            {'params': params['model']},
            x_ctrl, t, cond_emb,
            method=self.model.potential_from_input,
            training=True,
            rngs={'dropout': rng}
        )
        phi_pert = self.model.apply(
            {'params': params['model']},
            x_pert, t, cond_emb,
            method=self.model.potential_from_input,
            training=True,
            rngs={'dropout': rng}
        )

        diff = jnp.abs(phi_ctrl[:, None] - phi_pert[None, :])
        violations = jnp.maximum(0.0, self.margin - diff)
        loss_pair = jnp.mean(violations)
        loss_compact = jnp.var(phi_ctrl) + jnp.var(phi_pert)
        loss = loss_pair + 0.1 * loss_compact

        mean_diff = jnp.mean(phi_pert) - jnp.mean(phi_ctrl)
        learned_direction = jnp.sign(mean_diff)
        separation = jnp.abs(mean_diff)
        accuracy = jnp.mean((diff > 0.5 * self.margin).astype(jnp.float32))

        return loss, {
            'accuracy': accuracy,
            'separation': separation,
            'phi_ctrl_mean': jnp.mean(phi_ctrl),
            'phi_pert_mean': jnp.mean(phi_pert),
            'learned_direction': learned_direction,
            'compactness': loss_compact,
        }

    def _gate_regularizer_and_stats(self, params, x_0, x_1, t, cond_emb, rng):
        x_t = (1.0 - t[:, None]) * x_0 + t[:, None] * x_1
        _, comp = self.model.apply(
            {'params': params['model']},
            x_t, t, cond_emb,
            training=True,
            rngs={'dropout': rng},
            return_components=True,
        )
        gate_mean = jnp.mean(comp['guidance_gate'])
        guidance_ratio_mean = jnp.mean(comp['guidance_ratio'])
        trans_score = jnp.mean(comp['transition_score'])
        attr_score = jnp.mean(comp['attribution_score'])
        clip_scale_mean = jnp.mean(comp.get('clip_scale_mean', jnp.array(1.0, dtype=jnp.float32)))

        gate_low = jnp.square(jnp.maximum(0.10 - gate_mean, 0.0))
        gate_high = jnp.square(jnp.maximum(gate_mean - 0.70, 0.0))
        ratio_high = jnp.square(jnp.maximum(guidance_ratio_mean - self.model.max_guidance_ratio, 0.0))
        reg = gate_low + 0.5 * gate_high + 2.0 * ratio_high

        return reg, {
            'gate_mean': gate_mean,
            'guidance_ratio_mean': guidance_ratio_mean,
            'transition_score': trans_score,
            'attribution_score': attr_score,
            'clip_scale_mean': clip_scale_mean,
        }

    def _total_loss(self, params, batch, rng, ema_stats, aux_scale):
        rng1, rng2, rng3, rng4 = jax.random.split(rng, 4)
        x_ctrl = batch['x_ctrl']
        x_pert = batch['x_pert']
        t = batch['t']
        cond_emb = batch['cond_emb']

        loss_fm = self._flow_matching_loss(params, x_ctrl, x_pert, t, cond_emb, rng1)
        loss_end = self._endpoint_alignment_loss(params, x_ctrl, x_pert, cond_emb, rng2)

        fm_ref = jnp.maximum(jnp.asarray(ema_stats['fm'], dtype=jnp.float32), 1e-6)
        end_ref = jnp.maximum(jnp.asarray(ema_stats['recon'], dtype=jnp.float32), 1e-6)
        loss_fm_norm = loss_fm / jax.lax.stop_gradient(fm_ref)
        loss_end_norm = loss_end / jax.lax.stop_gradient(end_ref)

        if self.model.enable_dissipation:
            loss_diss_raw, diss_stats = self._dissipation_contrastive_loss(params, x_ctrl, x_pert, t, cond_emb, rng3)
            diss_ref = jnp.maximum(jnp.asarray(ema_stats['diss'], dtype=jnp.float32), 1e-6)
            loss_diss_norm = loss_diss_raw / jax.lax.stop_gradient(diss_ref)
            log_var_diss = params['aux']['log_var_diss']
            loss_diss_weighted = aux_scale * (jnp.exp(-log_var_diss) * loss_diss_norm + log_var_diss)
            auto_weight_diss = jnp.exp(-log_var_diss)
        else:
            loss_diss_raw = jnp.array(0.0, dtype=jnp.float32)
            loss_diss_norm = jnp.array(0.0, dtype=jnp.float32)
            loss_diss_weighted = jnp.array(0.0, dtype=jnp.float32)
            auto_weight_diss = jnp.array(0.0, dtype=jnp.float32)
            log_var_diss = jax.lax.stop_gradient(params['aux']['log_var_diss'])
            diss_stats = {
                'accuracy': jnp.array(0.0, dtype=jnp.float32),
                'separation': jnp.array(0.0, dtype=jnp.float32),
                'phi_ctrl_mean': jnp.array(0.0, dtype=jnp.float32),
                'phi_pert_mean': jnp.array(0.0, dtype=jnp.float32),
                'learned_direction': jnp.array(0.0, dtype=jnp.float32),
                'compactness': jnp.array(0.0, dtype=jnp.float32),
            }

        log_var_recon = params['aux']['log_var_recon']
        loss_end_weighted = aux_scale * self.endpoint_alignment_weight * (
            jnp.exp(-log_var_recon) * loss_end_norm + log_var_recon
        )
        auto_weight_recon = jnp.exp(-log_var_recon)

        gate_reg, gate_stats = self._gate_regularizer_and_stats(params, x_ctrl, x_pert, t, cond_emb, rng4)
        loss_total = loss_fm_norm + loss_diss_weighted + loss_end_weighted + self.gate_reg_weight * gate_reg

        aux = {
            'loss_fm': loss_fm,
            'loss_fm_norm': loss_fm_norm,
            'loss_diss_raw': loss_diss_raw,
            'loss_recon_raw': loss_end,
            'loss_diss_norm': loss_diss_norm,
            'loss_recon_norm': loss_end_norm,
            'loss_diss_weighted': loss_diss_weighted,
            'loss_recon_weighted': loss_end_weighted,
            'auto_weight_diss': auto_weight_diss,
            'auto_weight_recon': auto_weight_recon,
            'log_var_diss': log_var_diss,
            'log_var_recon': log_var_recon,
            'direction_weight': self.model.direction_weight_max * jax.nn.sigmoid(params['model']['raw_direction_weight'][0]),
            'aux_warmup': jnp.asarray(aux_scale, dtype=jnp.float32),
            'loss_w_penalty': jnp.array(0.0, dtype=jnp.float32),
            **diss_stats,
            **gate_stats,
        }
        return loss_total, aux

    @functools.partial(jax.jit, static_argnums=(0,))
    def _train_step_fast(self, params, opt_state, batch, rng, ema_stats, aux_scale):
        (loss, aux), grads = jax.value_and_grad(self._total_loss, has_aux=True)(
            params, batch, rng, ema_stats, aux_scale
        )
        updates, new_opt_state = self._optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)

        aux_min = {
            'loss_fm': aux['loss_fm'],
            'loss_fm_norm': aux['loss_fm_norm'],
            'loss_diss_raw': aux['loss_diss_raw'],
            'loss_recon_raw': aux['loss_recon_raw'],
            'loss_diss_norm': aux['loss_diss_norm'],
            'loss_recon_norm': aux['loss_recon_norm'],
            'loss_diss_weighted': aux['loss_diss_weighted'],
            'loss_recon_weighted': aux['loss_recon_weighted'],
            'auto_weight_diss': aux['auto_weight_diss'],
            'auto_weight_recon': aux['auto_weight_recon'],
            'log_var_diss': aux['log_var_diss'],
            'log_var_recon': aux['log_var_recon'],
            'direction_weight': aux['direction_weight'],
            'aux_warmup': aux['aux_warmup'],
            'loss_w_penalty': aux['loss_w_penalty'],
            'accuracy': aux.get('accuracy', jnp.array(0.0, dtype=jnp.float32)),
            'separation': aux.get('separation', jnp.array(0.0, dtype=jnp.float32)),
            'phi_ctrl_mean': aux.get('phi_ctrl_mean', jnp.array(0.0, dtype=jnp.float32)),
            'phi_pert_mean': aux.get('phi_pert_mean', jnp.array(0.0, dtype=jnp.float32)),
            'learned_direction': aux.get('learned_direction', jnp.array(0.0, dtype=jnp.float32)),
            'compactness': aux.get('compactness', jnp.array(0.0, dtype=jnp.float32)),
            'gate_mean': aux.get('gate_mean', jnp.array(0.0, dtype=jnp.float32)),
            'guidance_ratio_mean': aux.get('guidance_ratio_mean', jnp.array(0.0, dtype=jnp.float32)),
            'clip_scale_mean': aux.get('clip_scale_mean', jnp.array(1.0, dtype=jnp.float32)),
            'transition_score': aux.get('transition_score', jnp.array(0.0, dtype=jnp.float32)),
            'attribution_score': aux.get('attribution_score', jnp.array(0.0, dtype=jnp.float32)),
            'grad_norm_encoder': jnp.array(0.0, dtype=jnp.float32),
            'grad_norm_dissipation': jnp.array(0.0, dtype=jnp.float32),
        }
        return new_params, new_opt_state, loss, aux_min

    @functools.partial(jax.jit, static_argnums=(0,))
    def _train_step_log(self, params, opt_state, batch, rng, ema_stats, aux_scale):
        (loss, aux), grads = jax.value_and_grad(self._total_loss, has_aux=True)(
            params, batch, rng, ema_stats, aux_scale
        )
        updates, new_opt_state = self._optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)

        def _get_grad_norm(grads_tree, keywords):
            if isinstance(keywords, str):
                keywords = [keywords]
            leaves = []
            flat = flax.traverse_util.flatten_dict(grads_tree)
            for k, v in flat.items():
                path = '/'.join(str(ki) for ki in k)
                if any(key in path for key in keywords):
                    leaves.append(v)
            if leaves:
                return jnp.sqrt(sum(jnp.sum(l ** 2) for l in leaves))
            return jnp.array(0.0, dtype=jnp.float32)

        aux['grad_norm_encoder'] = _get_grad_norm(grads, ['model/tokenizer', 'model/encoder_block'])
        aux['grad_norm_dissipation'] = _get_grad_norm(grads, ['model/potential_net', 'model/gate_net', 'model/grad_proj'])
        return new_params, new_opt_state, loss, aux

    def _update_ema(self, current: EmaState, aux: dict) -> EmaState:
        d = self.ema_decay
        return EmaState(
            fm=d * current.fm + (1.0 - d) * float(aux['loss_fm']),
            diss=d * current.diss + (1.0 - d) * float(max(aux['loss_diss_raw'], 1e-8)),
            recon=d * current.recon + (1.0 - d) * float(max(aux['loss_recon_raw'], 1e-8)),
        )
    def _tree_l2_norm(self, tree):
        leaves = jax.tree_util.tree_leaves(tree)
        if not leaves:
            return jnp.array(0.0, dtype=jnp.float32)

        sq_sum = jnp.array(0.0, dtype=jnp.float32)
        for x in leaves:
            if x is None:
                continue
            arr = jnp.asarray(x)
            sq_sum = sq_sum + jnp.sum(jnp.square(arr))
        return jnp.sqrt(jnp.maximum(sq_sum, 1e-12))


    def _safe_grads(self, grads, clip_value=5.0):
        """
        1) 把 NaN/Inf 梯度清掉
        2) 计算总梯度范数
        3) 做一个额外的全局裁剪，避免训练后期偶发爆梯度
        """
        grads = jax.tree_util.tree_map(
            lambda g: None if g is None else jnp.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0),
            grads,
        )

        grad_norm = self._tree_l2_norm(grads)
        clip_value = jnp.asarray(clip_value, dtype=jnp.float32)
        scale = jnp.minimum(1.0, clip_value / (grad_norm + 1e-8))

        grads = jax.tree_util.tree_map(
            lambda g: None if g is None else g * scale,
            grads,
        )
        return grads, grad_norm


    def _module_grad_norm(self, grads, keywords):
        """
        统计某一组模块参数对应的梯度范数。
        keywords 可以是 ['encoder', 'tokenizer'] 这种关键词列表。
        """
        if grads is None:
            return 0.0

        try:
            flat = flax.traverse_util.flatten_dict(grads)
        except Exception:
            return 0.0

        sq_sum = 0.0
        for path, value in flat.items():
            if value is None:
                continue
            path_str = "/".join(str(p) for p in path)
            if any(k in path_str for k in keywords):
                arr = np.asarray(value)
                sq_sum += float(np.sum(arr * arr))

        return float(np.sqrt(max(sq_sum, 1e-12)))


    def _param_grad_norm(self, grads, path_prefix):
        """
        统计某个精确参数路径前缀的梯度范数。
        例如 ['model', 'raw_direction_weight']
        """
        if grads is None:
            return 0.0

        try:
            flat = flax.traverse_util.flatten_dict(grads)
        except Exception:
            return 0.0

        prefix = tuple(path_prefix)
        sq_sum = 0.0
        for path, value in flat.items():
            if value is None:
                continue
            if tuple(path[:len(prefix)]) == prefix:
                arr = np.asarray(value)
                sq_sum += float(np.sum(arr * arr))

        return float(np.sqrt(max(sq_sum, 1e-12)))

    def _snapshot_state(self):
        return {
            'params': jax.device_get(self._params),
            'opt_state': jax.device_get(self._opt_state),
            'ema_state': {
                'fm': float(self._ema_state.fm),
                'diss': float(self._ema_state.diss),
                'recon': float(self._ema_state.recon),
            },
            'history': copy.deepcopy(self.history),
            'initialized': bool(self._initialized),
            'seed': int(self.seed),
        }

    def restore_state(self, state_dict):
        self._params = jax.tree_util.tree_map(
            lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x,
            state_dict['params'],
        )
        self._opt_state = jax.tree_util.tree_map(
            lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x,
            state_dict['opt_state'],
        )
        ema = state_dict.get('ema_state', {})
        self._ema_state = EmaState(
            fm=float(ema.get('fm', 1.0)),
            diss=float(ema.get('diss', 1.0)),
            recon=float(ema.get('recon', 1.0)),
        )
        self.history = copy.deepcopy(state_dict.get('history', self.history))
        self._initialized = bool(state_dict.get('initialized', True))
        return self

    def save_checkpoint(self, path, extra=None):
        path = str(path)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        payload = {
            'trainer_state': self._snapshot_state(),
            'extra': extra or {},
        }
        with open(path, 'wb') as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    def load_checkpoint(self, path):
        with open(path, 'rb') as f:
            payload = pickle.load(f)
        self.restore_state(payload['trainer_state'])
        return payload.get('extra', {})

    def train(
        self,
        data_ctrl: np.ndarray,
        data_pert: np.ndarray,
        cond_embeddings: np.ndarray,
        num_iterations: int = 1000,
        batch_size: int = 256,
        log_freq: int = 50,
        save_dir: str = './flowbox_results',
        condition_sampler=None,
    ):
        os.makedirs(save_dir, exist_ok=True)
        log_freq = max(1, int(log_freq))

        data_ctrl = np.asarray(data_ctrl, dtype=np.float32)
        data_pert = np.asarray(data_pert, dtype=np.float32)
        cond_embeddings = np.asarray(cond_embeddings, dtype=np.float32)

        if not self._initialized:
            if condition_sampler is not None:
                init_pack = condition_sampler(batch_size)
                if len(init_pack) == 4:
                    sample_x_np, _, sample_cond_np, _ = init_pack
                else:
                    sample_x_np, _, sample_cond_np = init_pack
                sample_x = jnp.asarray(sample_x_np, dtype=jnp.float32)
                sample_cond = jnp.asarray(sample_cond_np, dtype=jnp.float32)
            else:
                sample_x = jnp.asarray(data_ctrl[:batch_size], dtype=jnp.float32)
                sample_cond = jnp.asarray(cond_embeddings[:1], dtype=jnp.float32)
                sample_cond = jnp.broadcast_to(sample_cond, (sample_x.shape[0], sample_cond.shape[-1]))
            self.init_model(sample_x, sample_cond)

        print('=' * 70)
        print('Starting FlowBox-X Training (MCFB + PGOA)')
        potential_status = 'ON' if self.model.enable_dissipation else 'OFF'
        print(f"Potential: {potential_status}")
        print(f'Warmup steps: {self.warmup_steps}, EMA decay: {self.ema_decay}')
        print(f'Endpoint alignment weight: {self.endpoint_alignment_weight}')
        print(f'Iterations: {num_iterations}, Batch: {batch_size}')
        sampler_status = 'ON' if condition_sampler is not None else 'OFF'
        print(f"Condition-aware sampler: {sampler_status}")
        print('=' * 70)

        n_ctrl = data_ctrl.shape[0]
        n_pert = data_pert.shape[0]
        start_time = time_module.time()
        rng_np = np.random.RandomState(self.seed)

        if condition_sampler is None:
            cond_embeddings_jnp = jnp.asarray(cond_embeddings, dtype=jnp.float32)
        else:
            cond_embeddings_jnp = None

        for step in range(num_iterations):
            self._rng, step_rng, t_rng = jax.random.split(self._rng, 3)
            need_log = (step % log_freq == 0) or (step == num_iterations - 1)

            if condition_sampler is not None:
                batch_pack = condition_sampler(batch_size)
                if len(batch_pack) == 4:
                    x_ctrl_np, x_pert_np, cond_emb_np, _meta = batch_pack
                else:
                    x_ctrl_np, x_pert_np, cond_emb_np = batch_pack
                x_ctrl = jnp.asarray(x_ctrl_np, dtype=jnp.float32)
                x_pert = jnp.asarray(x_pert_np, dtype=jnp.float32)
                cond_emb = jnp.asarray(cond_emb_np, dtype=jnp.float32)
                if cond_emb.ndim == 1:
                    cond_emb = jnp.broadcast_to(cond_emb[None, :], (batch_size, cond_emb.shape[-1]))
            else:
                idx_ctrl = rng_np.randint(0, n_ctrl, size=batch_size)
                idx_pert = rng_np.randint(0, n_pert, size=batch_size)
                x_ctrl = jnp.asarray(data_ctrl[idx_ctrl], dtype=jnp.float32)
                x_pert = jnp.asarray(data_pert[idx_pert], dtype=jnp.float32)
                if cond_embeddings.shape[0] >= batch_size:
                    cond_idx = rng_np.randint(0, cond_embeddings.shape[0], size=batch_size)
                    cond_emb = cond_embeddings_jnp[cond_idx]
                else:
                    cond_emb = jnp.broadcast_to(cond_embeddings_jnp[:1], (batch_size, cond_embeddings.shape[-1]))

            t = jax.random.uniform(t_rng, (batch_size,))
            batch = {
                'x_ctrl': x_ctrl,
                'x_pert': x_pert,
                't': t,
                'cond_emb': cond_emb,
            }
            aux_progress = min(1.0, (step + 1) / float(self.warmup_steps))
            aux_scale = float(aux_progress * aux_progress)
            ema_stats = {'fm': self._ema_state.fm, 'diss': self._ema_state.diss, 'recon': self._ema_state.recon}

            if need_log:
                self._params, self._opt_state, loss, aux = self._train_step_log(
                    self._params, self._opt_state, batch, step_rng, ema_stats, aux_scale
                )
            else:
                self._params, self._opt_state, loss, aux = self._train_step_fast(
                    self._params, self._opt_state, batch, step_rng, ema_stats, aux_scale
                )

            aux_py = {k: float(v) for k, v in aux.items()}
            self._ema_state = self._update_ema(self._ema_state, aux_py)

            if need_log:
                self.history['loss_total'].append(float(loss))
                self.history['loss_fm'].append(aux_py['loss_fm'])
                self.history['loss_fm_norm'].append(aux_py['loss_fm_norm'])

                self.history['loss_diss_raw'].append(aux_py['loss_diss_raw'])
                self.history['loss_recon_raw'].append(aux_py['loss_recon_raw'])
                self.history['loss_diss_norm'].append(aux_py['loss_diss_norm'])
                self.history['loss_recon_norm'].append(aux_py['loss_recon_norm'])
                self.history['loss_diss_weighted'].append(aux_py['loss_diss_weighted'])
                self.history['loss_recon_weighted'].append(aux_py['loss_recon_weighted'])
                self.history['loss_w_penalty'].append(aux_py.get('loss_w_penalty', 0.0))

                self.history['loss_dissipation'].append(aux_py['loss_diss_raw'])
                self.history['loss_reconstruction'].append(aux_py['loss_recon_raw'])
                self.history['loss_dissipation_norm'].append(aux_py['loss_diss_norm'])
                self.history['loss_reconstruction_norm'].append(aux_py['loss_recon_norm'])

                self.history['ranking_accuracy'].append(aux_py.get('accuracy', 0.0))
                self.history['grad_norm_encoder'].append(aux_py.get('grad_norm_encoder', 0.0))
                self.history['grad_norm_dissipation'].append(aux_py.get('grad_norm_dissipation', 0.0))
                self.history['grad_norm_total'].append(0.0)
                self.history['grad_norm_direction_weight'].append(0.0)
                self.history['grad_norm_decoder'].append(0.0)

                self.history['potential_separation'].append(aux_py.get('separation', 0.0))
                phi_ctrl = aux_py.get('phi_ctrl_mean', 0.0)
                phi_pert = aux_py.get('phi_pert_mean', 0.0)
                self.history['phi_ctrl_mean'].append(phi_ctrl)
                self.history['phi_pert_mean'].append(phi_pert)
                self.history['potential_ctrl_mean'].append(phi_ctrl)
                self.history['potential_pert_mean'].append(phi_pert)
                self.history['compactness'].append(aux_py.get('compactness', 0.0))
                self.history['potential_compactness'].append(aux_py.get('compactness', 0.0))
                self.history['learned_direction'].append(aux_py.get('learned_direction', 0.0))
                self.history['direction_weight'].append(aux_py.get('direction_weight', 0.0))

                self.history['auto_weight_diss'].append(aux_py.get('auto_weight_diss', 0.0))
                self.history['auto_weight_recon'].append(aux_py.get('auto_weight_recon', 0.0))
                self.history['log_var_diss'].append(aux_py.get('log_var_diss', 0.0))
                self.history['log_var_recon'].append(aux_py.get('log_var_recon', 0.0))
                self.history['aux_warmup'].append(aux_py.get('aux_warmup', 0.0))
                self.history['endpoint_alignment'].append(aux_py.get('loss_recon_raw', 0.0))
                self.history['gate_mean'].append(aux_py.get('gate_mean', 0.0))
                self.history['guidance_ratio_mean'].append(aux_py.get('guidance_ratio_mean', 0.0))
                self.history['clip_scale_mean'].append(aux_py.get('clip_scale_mean', 1.0))
                self.history['transition_score'].append(aux_py.get('transition_score', 0.0))
                self.history['attribution_score'].append(aux_py.get('attribution_score', 0.0))

                self.history['learned_endpoint_weight'].append(aux_py.get('endpoint_weight', 0.0))
                self.history['learned_gate_reg_weight'].append(aux_py.get('gate_reg_weight', 0.0))
                self.history['learned_direction_weight_max'].append(aux_py.get('direction_weight_max', float(self.model.direction_weight_max)))
                self.history['dynamic_guidance_ratio_cap'].append(getattr(self, '_dynamic_guidance_ratio_cap', 0.0))
                self.history['dynamic_release_threshold'].append(getattr(self, '_dynamic_release_threshold', 0.0))

                elapsed = time_module.time() - start_time
                eff = aux_py['direction_weight'] * aux_py.get('learned_direction', 0.0)
                eff_str = '->pert' if eff > 0 else '->ctrl' if eff < 0 else '?'
                print(
                    f"[{step:5d}/{num_iterations}] "
                    f"L={float(loss):.4f} | "
                    f"FM={aux_py['loss_fm']:.4f} | "
                    f"Pot(raw/norm/w)={aux_py['loss_diss_raw']:.4f}/{aux_py['loss_diss_norm']:.4f}/{aux_py['loss_diss_weighted']:.4f} | "
                    f"End(raw/norm/w)={aux_py['loss_recon_raw']:.4f}/{aux_py['loss_recon_norm']:.4f}/{aux_py['loss_recon_weighted']:.4f} | "
                    f"auto_w(d/e)={aux_py['auto_weight_diss']:.3f}/{aux_py['auto_weight_recon']:.3f} | "
                    f"w={aux_py['direction_weight']:.3f}{eff_str} | "
                    f"SepAcc={aux_py.get('accuracy', 0.0):.1%} | "
                    f"Sep={aux_py.get('separation', 0.0):.3f} | "
                    f"Gate={aux_py.get('gate_mean', 0.0):.3f} | "
                    f"GuideR={aux_py.get('guidance_ratio_mean', 0.0):.3f} | "
                    f"Clip={aux_py.get('clip_scale_mean', 1.0):.3f} | "
                    f"Trans={aux_py.get('transition_score', 0.0):.3f} | "
                    f"warmup={aux_py['aux_warmup']:.2f} | "
                    # f"∇enc={aux_py.get('grad_norm_encoder', 0.0):.2f} | "
                    # f"∇pot={aux_py.get('grad_norm_dissipation', 0.0):.2f} | "
                    f"{elapsed:.0f}s"
                )

        final_dir = self.history['learned_direction'][-1] if self.history['learned_direction'] else 0
        print(f"\nTraining complete! {time_module.time() - start_time:.0f}s")
        if self.model.enable_dissipation:
            effective = self.current_direction_weight() * final_dir
            phi_order = 'Phi(pert) > Phi(ctrl)' if final_dir > 0 else 'Phi(ctrl) > Phi(pert)' if final_dir < 0 else 'unclear'
            helpful = 'ALIGNED' if effective > 0 else 'OPPOSED' if effective < 0 else 'UNCLEAR'
            print(f'Potential ordering: {phi_order}')
            print(f'Direction weight w = {self.current_direction_weight():.4f}')
            print(f'Guidance: {helpful}')
            if self.history['auto_weight_diss']:
                print(f"Learned auto_weight_diss = {self.history['auto_weight_diss'][-1]:.4f}")
            if self.history['auto_weight_recon']:
                print(f"Learned auto_weight_recon = {self.history['auto_weight_recon'][-1]:.4f}")

        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
            json.dump({k: [float(vi) for vi in v] for k, v in self.history.items()}, f)
        try:
            self.save_checkpoint(
                os.path.join(save_dir, 'last_model.pkl'),
                extra={
                    'final_loss': float(self.history['loss_total'][-1]) if self.history['loss_total'] else None,
                    'direction_weight_final': float(self.current_direction_weight()) if hasattr(self, 'current_direction_weight') else None,
                    'history_len': int(len(self.history['loss_total'])),
                },
            )
        except Exception as e:
            print(f'Warning: failed to save last checkpoint: {e}')
        return self._params

    def predict(self, x_source, cond_emb, n_steps=100):
        dt = 1.0 / n_steps
        x = jnp.array(x_source)
        cond = jnp.array(cond_emb)
        if cond.ndim == 1:
            cond = cond[None, :]
        if cond.shape[0] != x.shape[0]:
            cond = jnp.broadcast_to(cond[:1], (x.shape[0], cond.shape[-1]))
        predict_rng = jax.random.PRNGKey(42)
        for i in range(n_steps):
            t = jnp.full((x.shape[0],), i * dt, dtype=jnp.float32)
            v = self.model.apply(
                {'params': _get_model_params(self)},
                x, t, cond,
                training=False,
                rngs={'dropout': predict_rng}
            )
            x = x + dt * v
        return np.array(x)


# =========================================================================
# Module 8: Gradient Flow Check
# =========================================================================
def check_gradient_flow(trainer: FlowBoxTrainer, sample_batch: dict, verbose=True):
    print('\n' + '=' * 70)
    print('Gradient Flow Check')
    print('=' * 70)

    rng = jax.random.PRNGKey(0)
    ema_stats = {'fm': 1.0, 'diss': 1.0, 'recon': 1.0}
    aux_scale = 1.0
    (loss, aux), grads_total = jax.value_and_grad(trainer._total_loss, has_aux=True)(
        trainer._params, sample_batch, rng, ema_stats, aux_scale
    )

    def diss_only(params):
        loss_d, _ = trainer._dissipation_contrastive_loss(
            params,
            sample_batch['x_ctrl'],
            sample_batch['x_pert'],
            sample_batch['t'],
            sample_batch['cond_emb'],
            rng
        )
        return loss_d

    grads_diss = jax.grad(diss_only)(trainer._params)

    report = {}
    module_keywords = {
        'encoder': ['model/tokenizer', 'model/encoder_block'],
        'decoder': ['model/decoder', 'model/output_refiner'],
        'flow_net': ['model/flow_backbone'],
        'dissipation_net': ['model/potential_net', 'model/grad_proj'],
        'gate_net': ['model/gate_net'],
    }

    flat_total = flax.traverse_util.flatten_dict(grads_total)
    flat_diss = flax.traverse_util.flatten_dict(grads_diss)

    for mod, keywords in module_keywords.items():
        leaves_total = [v for k, v in flat_total.items() if any(key in '/'.join(str(x) for x in k) for key in keywords)]
        leaves_diss = [v for k, v in flat_diss.items() if any(key in '/'.join(str(x) for x in k) for key in keywords)]

        norm_total = float(jnp.sqrt(sum(jnp.sum(l ** 2) for l in leaves_total))) if leaves_total else 0.0
        norm_diss = float(jnp.sqrt(sum(jnp.sum(l ** 2) for l in leaves_diss))) if leaves_diss else 0.0
        n_nonzero_diss = sum(int(jnp.sum(jnp.abs(l) > 1e-10)) for l in leaves_diss) if leaves_diss else 0
        report[mod] = {
            'grad_norm_total': norm_total,
            'grad_norm_diss_only': norm_diss,
            'n_nonzero_diss': n_nonzero_diss,
        }

    if verbose:
        print(f"\n{'Module':20s} | {'L_total grad':>14s} | {'L_diss grad':>14s} | {'Status':>8s}")
        print('-' * 70)
        for mod, stats in report.items():
            has_grad = stats['grad_norm_diss_only'] > 1e-10
            status = 'PASS' if has_grad else 'NO GRAD'
            print(f"{mod:20s} | {stats['grad_norm_total']:14.6f} | {stats['grad_norm_diss_only']:14.6f} | {status:>8s}")

        enc_has_grad = report['encoder']['grad_norm_diss_only'] > 1e-10
        print('\n' + '=' * 70)
        print('PASS: dissipation gradient propagates to Encoder!' if enc_has_grad else 'FAIL: dissipation gradient does NOT reach Encoder!')
        print('=' * 70)
    return report


# =========================================================================
# Module 9: Ablation Experiment
# =========================================================================
class AblationExperiment:
    def __init__(self, data_ctrl, data_pert, cond_embeddings, gene_dim,
                 condition_dim=256, n_repeats=5, seed=42,
                 warmup_steps=1000, ema_decay=0.99,
                 condition_sampler=None,
                 endpoint_alignment_weight=0.25,
                 gate_reg_weight=0.01,
                 rollout_steps_train=6,
                 model_kwargs=None):
        self.data_ctrl = data_ctrl
        self.data_pert = data_pert
        self.cond_emb = cond_embeddings
        self.gene_dim = gene_dim
        self.condition_dim = condition_dim
        self.n_repeats = n_repeats
        self.seed = seed
        self.warmup_steps = warmup_steps
        self.ema_decay = ema_decay
        self.condition_sampler = condition_sampler
        self.endpoint_alignment_weight = endpoint_alignment_weight
        self.gate_reg_weight = gate_reg_weight
        self.rollout_steps_train = rollout_steps_train
        self.model_kwargs = {} if model_kwargs is None else dict(model_kwargs)
        self.results = {'enabled': [], 'disabled': []}
        self.p_value_mse = 1.0
        self.p_value_dist = 1.0

    def run(self, num_iterations=500, batch_size=128, save_dir='./ablation'):
        os.makedirs(save_dir, exist_ok=True)
        print('=' * 70)
        print('Ablation Experiment')
        print(f'Repeats: {self.n_repeats}')
        print(f'Iterations: {num_iterations}')
        print('=' * 70)

        for repeat in range(self.n_repeats):
            seed = self.seed + repeat
            for enable in [True, False]:
                label = 'enabled' if enable else 'disabled'
                repeat_status = 'ON' if enable else 'OFF'
                print(f"\n--- Repeat {repeat+1}/{self.n_repeats}, Potential: {repeat_status} ---")

                model = FlowBoxModel(
                    gene_dim=self.gene_dim,
                    condition_dim=self.condition_dim,
                    gamma=0.1 if enable else 0.0,
                    enable_dissipation=enable,
                    **self.model_kwargs,
                )
                trainer = FlowBoxTrainer(
                    model=model,
                    ranking_margin=1.0,
                    seed=seed,
                    warmup_steps=self.warmup_steps,
                    ema_decay=self.ema_decay,
                    endpoint_alignment_weight=self.endpoint_alignment_weight,
                    gate_reg_weight=self.gate_reg_weight,
                    rollout_steps_train=self.rollout_steps_train,
                )
                trainer.train(
                    self.data_ctrl, self.data_pert, self.cond_emb,
                    num_iterations=num_iterations,
                    batch_size=batch_size,
                    log_freq=num_iterations,
                    save_dir=os.path.join(save_dir, f'{label}_{repeat}'),
                    condition_sampler=self.condition_sampler,
                )
                pred = trainer.predict(self.data_ctrl[:VIZ_MAX_PRED], self.cond_emb[:1])
                from scipy.spatial.distance import cdist
                n_eval = min(VIZ_MAX_PRED, self.data_pert.shape[0], pred.shape[0])
                dist_matrix = cdist(pred[:n_eval], self.data_pert[:n_eval])
                metrics = {
                    'mse': float(np.mean((pred[:n_eval] - self.data_pert[:n_eval]) ** 2)),
                    'mean_dist': float(np.mean(dist_matrix)),
                    'final_loss': trainer.history['loss_total'][-1],
                    'final_ranking_acc': trainer.history['ranking_accuracy'][-1] if enable else 0.0,
                    'potential_separation': trainer.history['potential_separation'][-1] if enable else 0.0,
                    'learned_direction': trainer.history['learned_direction'][-1] if enable else 0.0,
                    'direction_weight': trainer.history['direction_weight'][-1] if enable else 0.0,
                    'auto_weight_diss': trainer.history['auto_weight_diss'][-1] if enable else 0.0,
                    'auto_weight_recon': trainer.history['auto_weight_recon'][-1] if enable else 0.0,
                    'endpoint_alignment': trainer.history['endpoint_alignment'][-1],
                    'gate_mean': trainer.history['gate_mean'][-1],
                    'history': trainer.history,
                }
                self.results[label].append(metrics)
                print(f"MSE: {metrics['mse']:.4f}, Dist: {metrics['mean_dist']:.4f}")
                if enable:
                    ld = metrics['learned_direction']
                    dw = metrics['direction_weight']
                    eff = ld * dw
                    print(
                        f"Phi ordering: {'pert>ctrl' if ld > 0 else 'ctrl>pert' if ld < 0 else 'unclear'}, "
                        f"w={dw:.4f}, effective: {'->pert' if eff > 0 else '->ctrl' if eff < 0 else 'unclear'}, "
                        f"auto_w(d/e)=({metrics['auto_weight_diss']:.3f},{metrics['auto_weight_recon']:.3f})"
                    )
        self._statistical_test()
        return self.results

    def _statistical_test(self):
        mse_enabled = [r['mse'] for r in self.results['enabled']]
        mse_disabled = [r['mse'] for r in self.results['disabled']]
        dist_enabled = [r['mean_dist'] for r in self.results['enabled']]
        dist_disabled = [r['mean_dist'] for r in self.results['disabled']]
        print('\n' + '=' * 70)
        print('Ablation Statistical Test')
        print('=' * 70)
        if len(mse_enabled) > 1 and len(mse_disabled) > 1:
            _, p_val_mse = ttest_ind(mse_disabled, mse_enabled, alternative='greater')
            _, p_val_dist = ttest_ind(dist_disabled, dist_enabled, alternative='greater')
            print(f"\nMSE:\n  ON:  {np.mean(mse_enabled):.4f} +/- {np.std(mse_enabled):.4f}\n  OFF: {np.mean(mse_disabled):.4f} +/- {np.std(mse_disabled):.4f}\n  p={p_val_mse:.6f}")
            print(f"\nDistance:\n  ON:  {np.mean(dist_enabled):.4f} +/- {np.std(dist_enabled):.4f}\n  OFF: {np.mean(dist_disabled):.4f} +/- {np.std(dist_disabled):.4f}\n  p={p_val_dist:.6f}")
            self.p_value_mse = p_val_mse
            self.p_value_dist = p_val_dist
        else:
            print('Insufficient samples for statistical test')
# Module 12: 可视化系统
# =========================================================================
def plot_field_potential_2d(
    trainer_enabled: FlowBoxTrainer,
    trainer_disabled: FlowBoxTrainer,
    data_ctrl: np.ndarray,
    data_pert: np.ndarray,
    save_path: str = 'viz_01_field_potential_2d.png',
    n_grid: int = 30,
):
    from sklearn.decomposition import PCA

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    fig, axes = plt.subplots(1, 2, figsize=(20, 9))

    ctrl_sub = _subsample(data_ctrl, VIZ_MAX_POINTS)
    pert_sub = _subsample(data_pert, VIZ_MAX_POINTS)
    combined = np.vstack([ctrl_sub, pert_sub])
    pca = PCA(n_components=2)
    combined_2d = pca.fit_transform(combined)
    n_ctrl_sub = len(ctrl_sub)
    ctrl_2d = combined_2d[:n_ctrl_sub]
    pert_2d = combined_2d[n_ctrl_sub:]

    for idx, (trainer, title_suffix, ax) in enumerate([
        (trainer_enabled, 'Potential ON (adaptive weighting)', axes[0]),
        (trainer_disabled, 'Potential OFF (Ablation)', axes[1]),
    ]):
        if trainer is None or trainer._params is None:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                    transform=ax.transAxes, fontsize=14)
            ax.set_title(title_suffix, fontsize=14, fontweight='bold')
            continue

        x_min, x_max = combined_2d[:, 0].min() - 1, combined_2d[:, 0].max() + 1
        y_min, y_max = combined_2d[:, 1].min() - 1, combined_2d[:, 1].max() + 1
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, n_grid),
            np.linspace(y_min, y_max, n_grid)
        )
        grid_2d = np.column_stack([xx.ravel(), yy.ravel()])
        grid_gene = pca.inverse_transform(grid_2d)

        phi_values = []
        batch_sz = 100
        for i in range(0, len(grid_gene), batch_sz):
            batch_x = jnp.array(grid_gene[i:i+batch_sz])
            bs = batch_x.shape[0]
            cond_dummy = jnp.zeros((bs, trainer.model.condition_dim))
            t_val = jnp.full(bs, 0.5)
            _, components = trainer.model.apply(
                {'params': _get_model_params(trainer)},
                batch_x, t_val, cond_dummy,
                training=False,
                return_components=True
            )
            phi_values.append(np.array(components['phi']))

        phi_grid = np.concatenate(phi_values).reshape(n_grid, n_grid)

        contour = ax.contourf(xx, yy, phi_grid, levels=50, cmap=FLOWBOX_CMAP, alpha=0.7)
        plt.colorbar(contour, ax=ax, label='Phi(z,t)')

        ax.scatter(ctrl_2d[:, 0], ctrl_2d[:, 1], c=HEALTH_COLOR,
                   s=15, alpha=0.6, label='Control', edgecolors='white', linewidths=0.3)
        ax.scatter(pert_2d[:, 0], pert_2d[:, 1], c=DISEASE_COLOR,
                   s=15, alpha=0.6, label='Perturbed', edgecolors='white', linewidths=0.3)

        n_traj = min(5, len(data_ctrl))
        for j in range(n_traj):
            traj = [ctrl_2d[j]]
            x_curr = jnp.array(data_ctrl[j:j+1])
            cond = jnp.zeros((1, trainer.model.condition_dim))
            for step in range(20):
                t_val = jnp.array([step / 20.0])
                v = trainer.model.apply(
                    {'params': _get_model_params(trainer)},
                    x_curr, t_val, cond, training=False
                )
                x_curr = x_curr + 0.05 * v
                pt_2d = pca.transform(np.array(x_curr))
                traj.append(pt_2d[0])
            traj = np.array(traj)
            color = ENABLED_COLOR if idx == 0 else DISABLED_COLOR
            ax.plot(traj[:, 0], traj[:, 1], '-', color=color,
                    alpha=0.8, linewidth=1.5)
            ax.scatter(traj[-1, 0], traj[-1, 1], c=color,
                       s=50, marker='*', zorder=5)

        ax.set_title(title_suffix, fontsize=14, fontweight='bold')
        ax.set_xlabel('PC1', fontsize=12)
        ax.set_ylabel('PC2', fontsize=12)
        ax.legend(loc='upper right', fontsize=9)

    fig.suptitle('FlowBox: Field-Potential 2D\n'
                 'Automatic loss balancing, direction learned from data',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    mat_path = save_path.replace('.png', '.mat').replace('.jpg', '.mat')
    mat_data = {'ctrl_2d': ctrl_2d, 'pert_2d': pert_2d}
    for trainer, label in [(trainer_enabled, 'enabled'), (trainer_disabled, 'disabled')]:
        if trainer is not None and trainer._params is not None:
            x_min, x_max = combined_2d[:, 0].min() - 1, combined_2d[:, 0].max() + 1
            y_min, y_max = combined_2d[:, 1].min() - 1, combined_2d[:, 1].max() + 1
            xx_m, yy_m = np.meshgrid(
                np.linspace(x_min, x_max, n_grid), np.linspace(y_min, y_max, n_grid))
            grid_2d_m = np.column_stack([xx_m.ravel(), yy_m.ravel()])
            grid_gene_m = pca.inverse_transform(grid_2d_m)
            phi_vals_m = []
            for ii in range(0, len(grid_gene_m), 100):
                bx = jnp.array(grid_gene_m[ii:ii+100])
                bs = bx.shape[0]
                _, comp = trainer.model.apply(
                    {'params': _get_model_params(trainer)},
                    bx, jnp.full(bs, 0.5), jnp.zeros((bs, trainer.model.condition_dim)),
                    training=False, return_components=True)
                phi_vals_m.append(np.array(comp['phi']))
            mat_data[f'xx_{label}'] = xx_m
            mat_data[f'yy_{label}'] = yy_m
            mat_data[f'phi_grid_{label}'] = np.concatenate(phi_vals_m).reshape(n_grid, n_grid)
    savemat(mat_path, mat_data)
    print(f"  MAT saved: {mat_path}")

    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_3d_potential_landscape(
    trainer: FlowBoxTrainer,
    data_ctrl: np.ndarray,
    data_pert: np.ndarray = None,
    initial_params: dict = None,
    save_path: str = 'viz_02_3d_landscape.png',
    n_grid: int = 40,
):
    from sklearn.decomposition import PCA

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    fig = plt.figure(figsize=(20, 9))

    if data_pert is not None:
        combined = np.vstack([_subsample(data_ctrl, VIZ_MAX_POINTS),
                              _subsample(data_pert, VIZ_MAX_POINTS)])
    else:
        combined = _subsample(data_ctrl, VIZ_MAX_POINTS)

    pca = PCA(n_components=2)
    pca.fit(combined)
    ctrl_2d = pca.transform(_subsample(data_ctrl, VIZ_MAX_POINTS))
    pert_2d = pca.transform(_subsample(data_pert, VIZ_MAX_POINTS)) if data_pert is not None else None

    x_min, x_max = ctrl_2d[:, 0].min() - 1, ctrl_2d[:, 0].max() + 1
    y_min, y_max = ctrl_2d[:, 1].min() - 1, ctrl_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, n_grid),
        np.linspace(y_min, y_max, n_grid)
    )
    grid_2d = np.column_stack([xx.ravel(), yy.ravel()])
    grid_gene = pca.inverse_transform(grid_2d)

    init_model_params = None
    if initial_params is not None:
        init_model_params = _get_model_params(initial_params)

    trained_model_params = _get_model_params(trainer)

    for subplot_idx, (params, title) in enumerate([
        (init_model_params, 'Before Training (Random Init)'),
        (trained_model_params, 'After Training (Learned)'),
    ]):
        ax = fig.add_subplot(1, 2, subplot_idx + 1, projection='3d')

        if params is None:
            rng = jax.random.PRNGKey(999)
            sample = jnp.zeros((1, trainer.model.gene_dim))
            t_sample = jnp.zeros(1)
            cond_sample = jnp.zeros((1, trainer.model.condition_dim))
            params = trainer.model.init(
                {'params': rng, 'dropout': rng},
                sample, t_sample, cond_sample
            )['params']

        phi_values = []
        for i in range(0, len(grid_gene), 100):
            batch_x = jnp.array(grid_gene[i:i+100])
            bs = batch_x.shape[0]
            cond_dummy = jnp.zeros((bs, trainer.model.condition_dim))
            t_val = jnp.full(bs, 0.5)
            _, components = trainer.model.apply(
                {'params': params},
                batch_x, t_val, cond_dummy,
                training=False,
                return_components=True
            )
            phi_values.append(np.array(components['phi']))

        phi_grid = np.concatenate(phi_values).reshape(n_grid, n_grid)

        ax.plot_surface(
            xx, yy, phi_grid, cmap=FLOWBOX_CMAP,
            alpha=0.85, linewidth=0.2, edgecolor='gray'
        )

        z_min = phi_grid.min()
        ax.scatter(ctrl_2d[:, 0], ctrl_2d[:, 1],
                   zs=z_min - 0.5, zdir='z',
                   c=HEALTH_COLOR, s=8, alpha=0.4, label='Control')
        if pert_2d is not None:
            ax.scatter(pert_2d[:, 0], pert_2d[:, 1],
                       zs=z_min - 0.5, zdir='z',
                       c=DISEASE_COLOR, s=8, alpha=0.4, label='Perturbed')

        ax.set_xlabel('PC1', fontsize=10)
        ax.set_ylabel('PC2', fontsize=10)
        ax.set_zlabel('Phi (Potential)', fontsize=10)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.view_init(elev=30, azim=45)
        ax.legend(fontsize=8)

    fig.suptitle('FlowBox: 3D Potential Landscape\n'
                 'Left: Random Init | Right: After Training',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    mat_path = save_path.replace('.png', '.mat')
    mat_data = {'xx': xx, 'yy': yy, 'ctrl_2d': ctrl_2d}
    if pert_2d is not None:
        mat_data['pert_2d'] = pert_2d

    for p, plabel in [(init_model_params, 'init'), (trained_model_params, 'trained')]:
        if p is not None:
            pv = []
            for ii in range(0, len(grid_gene), 100):
                bx = jnp.array(grid_gene[ii:ii+100])
                bs = bx.shape[0]
                _, comp = trainer.model.apply(
                    {'params': p}, bx, jnp.full(bs, 0.5),
                    jnp.zeros((bs, trainer.model.condition_dim)),
                    training=False, return_components=True)
                pv.append(np.array(comp['phi']))
            mat_data[f'phi_grid_{plabel}'] = np.concatenate(pv).reshape(n_grid, n_grid)
    savemat(mat_path, mat_data)
    print(f"  MAT saved: {mat_path}")

    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_perturbation_animation(
    trainer_enabled: FlowBoxTrainer,
    trainer_disabled: FlowBoxTrainer,
    data_ctrl: np.ndarray,
    save_path: str = 'viz_03_perturbation_animation.gif',
    n_frames: int = 30,
    n_cells: int = 50,
):
    from sklearn.decomposition import PCA

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    pca = PCA(n_components=2)
    pca.fit(_subsample(data_ctrl, VIZ_MAX_POINTS))

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    trajectories = {}
    for name, trainer in [('ON', trainer_enabled), ('OFF', trainer_disabled)]:
        if trainer is None or trainer._params is None:
            trajectories[name] = None
            continue

        trajs = []
        x_curr = jnp.array(data_ctrl[:n_cells])
        cond = jnp.zeros((n_cells, trainer.model.condition_dim))

        for frame in range(n_frames + 1):
            t_val = frame / n_frames
            pts_2d = pca.transform(np.array(x_curr))
            trajs.append(pts_2d.copy())

            if frame < n_frames:
                t = jnp.full(n_cells, t_val)
                v = trainer.model.apply(
                    {'params': _get_model_params(trainer)},
                    x_curr, t, cond, training=False
                )
                x_curr = x_curr + (1.0 / n_frames) * v

        trajectories[name] = np.array(trajs)

    def update(frame):
        for ax in axes:
            ax.clear()

        for name, color, ax in [
            ('ON', ENABLED_COLOR, axes[0]),
            ('OFF', DISABLED_COLOR, axes[1]),
        ]:
            traj = trajectories[name]
            if traj is None:
                ax.text(0.5, 0.5, 'No data', ha='center', transform=ax.transAxes)
                continue

            for f in range(max(0, frame - 5), frame + 1):
                alpha = 0.1 + 0.15 * (f - max(0, frame - 5))
                ax.scatter(traj[f, :, 0], traj[f, :, 1],
                           c=color, s=15, alpha=alpha)

            ax.scatter(traj[frame, :, 0], traj[frame, :, 1],
                       c=color, s=40, edgecolors='black', linewidths=0.5)

            for j in range(n_cells):
                if frame > 0:
                    trail = traj[max(0, frame-5):frame+1, j, :]
                    ax.plot(trail[:, 0], trail[:, 1], '-', color=color,
                            alpha=0.5, linewidth=0.8)

            ax.set_title(f'Potential {name} | t={frame/n_frames:.2f}',
                         fontsize=13, fontweight='bold')
            ax.set_xlabel('PC1')
            ax.set_ylabel('PC2')

        fig.suptitle(f'FlowBox: Cell Evolution (Frame {frame}/{n_frames})',
                     fontsize=14)

    anim = animation.FuncAnimation(fig, update, frames=n_frames + 1, interval=150)

    mat_path = save_path.replace('.gif', '.mat')
    mat_data = {}
    for name in ['ON', 'OFF']:
        if trajectories[name] is not None:
            mat_data[f'traj_{name}'] = trajectories[name]
    savemat(mat_path, mat_data)
    print(f"  MAT saved: {mat_path}")

    anim.save(save_path, writer='pillow', fps=8)
    plt.close()
    print(f"Saved: {save_path}")


def plot_architecture_diagram(
    gradient_report: dict = None,
    save_path: str = 'viz_04_architecture.png'
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    fig, ax = plt.subplots(1, 1, figsize=(18, 12))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 12)
    ax.axis('off')

    modules = {
        'input':    (1, 9, 2.5, 1.5, '#E3F2FD', 'Input\nX'),
        'encoder':  (5, 9, 2.5, 1.5, '#BBDEFB', 'Encoder\nX -> z'),
        'flownet':  (5, 6, 2.5, 1.5, '#C8E6C9', 'FlowNet\nv_base(z,t,c)'),
        'dissnet':  (10, 6, 2.5, 1.5, '#FFCDD2', 'DissipationNet\nPhi(z,t)'),
        'fusion':   (7.5, 3.5, 3, 1.5, '#FFF9C4', 'v = v_base + w*grad_Phi\n(w bounded & learned)'),
        'attention': (7.5, 1.5, 3, 1.2, '#E1BEE7', 'Attention'),
        'decoder':  (13, 1.5, 2.5, 1.5, '#BBDEFB', 'Decoder\nz -> v'),
        'output':   (13, 9, 2.5, 1.5, '#E8F5E9', 'Output\nv'),
        'time':     (1, 6, 2, 1.2, '#FFE0B2', 'Time Emb\nSine(t)'),
        'cond':     (1, 3.5, 2, 1.2, '#D1C4E9', 'Condition\nc'),
    }

    for _, (x, y, w, h, color, label) in modules.items():
        rect = plt.Rectangle((x, y), w, h, linewidth=2,
                             edgecolor='black', facecolor=color, alpha=0.9)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, label, ha='center', va='center',
                fontsize=9, fontweight='bold')

    arrows_data = [
        (3.5, 9.75, 5, 9.75),
        (6.25, 9, 6.25, 7.5),
        (7.5, 9, 11.25, 7.5),
        (6.25, 6, 8, 5),
        (11.25, 6, 10, 5),
        (9, 3.5, 9, 2.7),
        (10.5, 2.1, 13, 2.1),
        (14.25, 3, 14.25, 9),
        (3, 6.6, 5, 6.75),
        (3, 4.1, 5, 4.1),
    ]

    for x1, y1, x2, y2 in arrows_data:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='black', lw=2))

    if gradient_report:
        grad_arrows = [
            (11.25, 6, 6.25, 9, 'encoder'),
            (11.25, 7.5, 11.25, 6, 'dissipation_net'),
        ]

        for x1, y1, x2, y2, mod in grad_arrows:
            has_grad = gradient_report.get(mod, {}).get('grad_norm_diss_only', 0) > 1e-10
            color = '#F44336' if has_grad else '#BDBDBD'
            style = '->' if has_grad else '-|>'
            ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle=style, color=color,
                                        lw=2.5, linestyle='dashed'))

            mid_x, mid_y = (x1+x2)/2, (y1+y2)/2
            label = 'grad L_contrast PASS' if has_grad else 'grad L_contrast FAIL'
            ax.text(mid_x + 0.3, mid_y + 0.3, label, fontsize=8,
                    color=color, fontweight='bold')

    ax.text(1, 0.5, 'Black = Forward | Red dashed = Gradient backprop',
            fontsize=10, style='italic')

    ax.text(8.2, 4.3,
            'Adaptive loss balancing:\n'
            'L = L_fm + auto(L_diss) + auto(L_recon)\n'
            'w = w_max * sigmoid(raw_w)',
            fontsize=11, fontweight='bold', color='#FF5722',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF3E0'))

    ax.set_title('FlowBox Architecture', fontsize=16, fontweight='bold')

    mat_path = save_path.replace('.png', '.mat')
    mat_data = {}
    if gradient_report:
        for mod, stats in gradient_report.items():
            for k, v in stats.items():
                mat_data[f'{mod}_{k}'] = float(v) if isinstance(v, (int, float, np.floating)) else v
    savemat(mat_path, mat_data)
    print(f"  MAT saved: {mat_path}")

    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_training_dynamics(
    history_enabled: dict,
    history_disabled: dict = None,
    save_path: str = 'viz_05_training_dynamics.png',
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    fig, axes = plt.subplots(3, 3, figsize=(24, 16))

    plots = [
        ('loss_total', 'Total Loss L_total', axes[0, 0]),
        ('loss_fm', 'Flow Matching Loss L_FM', axes[0, 1]),
        ('ranking_accuracy', 'Separation Acc\n|Phi(A)-Phi(B)| > ξ/2', axes[0, 2]),
        ('auto_weight_diss', 'Adaptive Weight\nDissipation', axes[1, 0]),
        ('auto_weight_recon', 'Adaptive Weight\nReconstruction', axes[1, 1]),
        ('direction_weight', 'Direction Weight w\n(bounded tanh)', axes[1, 2]),
        ('grad_norm_encoder', 'Encoder Grad Norm\n(from L_contrastive)', axes[2, 0]),
        ('grad_norm_dissipation', 'DissipationNet Grad Norm', axes[2, 1]),
        ('potential_separation', 'Potential Separation\n|E[Phi(pert)]-E[Phi(ctrl)]|', axes[2, 2]),
    ]

    for key, title, ax in plots:
        if key in history_enabled and history_enabled[key]:
            steps = range(len(history_enabled[key]))
            ax.plot(steps, history_enabled[key], color=ENABLED_COLOR,
                    label='Potential ON', linewidth=1.5, alpha=0.8)

            window = min(50, len(history_enabled[key]) // 5 + 1)
            if window > 1:
                smoothed = np.convolve(
                    history_enabled[key],
                    np.ones(window) / window, mode='valid'
                )
                ax.plot(range(window-1, window-1+len(smoothed)), smoothed,
                        color=ENABLED_COLOR, linewidth=2.5)

        if history_disabled and key in history_disabled and history_disabled[key]:
            steps = range(len(history_disabled[key]))
            ax.plot(steps, history_disabled[key], color=DISABLED_COLOR,
                    label='Potential OFF', linewidth=1.5, alpha=0.5, linestyle='--')

        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Training Step')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        if key == 'ranking_accuracy':
            ax.axhline(0.9, color='red', linestyle=':', alpha=0.5, label='Target 90%')
            ax.axhline(0.5, color='gray', linestyle=':', alpha=0.3, label='Random 50%')
            ax.set_ylim(0, 1.05)
            ax.legend(fontsize=8)

        if key == 'direction_weight':
            ax.axhline(0, color='gray', linestyle=':', alpha=0.5, label='w=0')
            ax.legend(fontsize=8)

    fig.suptitle('FlowBox: Training Dynamics\n'
                 'Adaptive loss balancing + learned bounded direction weight',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    mat_path = save_path.replace('.png', '.mat')
    mat_data = {}
    for k, v in history_enabled.items():
        if v:
            mat_data[f'enabled_{k}'] = np.array(v, dtype=np.float64)
    if history_disabled:
        for k, v in history_disabled.items():
            if v:
                mat_data[f'disabled_{k}'] = np.array(v, dtype=np.float64)
    savemat(mat_path, mat_data)
    print(f"  MAT saved: {mat_path}")

    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")



def _compute_highdim_embedding(
    X: np.ndarray,
    method: str = 'spectral',
    n_components: int = 3,
    random_state: int = 42,
):
    """
    将高维 gene-space 轨迹压到 2D / 3D 可视化空间。
    说明：
    - PCA: 最稳健，可解释线性主方向
    - spectral / diffmap: 更适合连续轨迹与流形结构
    - UMAP: 更适合局部邻域
    - PHATE: 更适合连续过渡，但依赖可选安装

    为了兼顾稳定性与大规模基因维度，这里先做一个轻量 pre-PCA 再跑非线性嵌入。
    """
    from sklearn.decomposition import PCA

    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f'Embedding input must be 2D, got shape={X.shape}')
    if len(X) == 0:
        raise ValueError('Empty embedding input.')

    n_components = int(max(2, min(n_components, X.shape[0] - 1 if X.shape[0] > 1 else 2)))
    method_req = str(method).lower()
    method_used = method_req

    X_work = X - X.mean(axis=0, keepdims=True)
    if X_work.shape[1] > 64 and X_work.shape[0] > 8:
        pre_dim = int(min(64, max(8, X_work.shape[0] - 1), X_work.shape[1]))
        X_work = PCA(n_components=pre_dim, random_state=random_state).fit_transform(X_work)

    try:
        if method_req == 'pca':
            emb = PCA(n_components=n_components, random_state=random_state).fit_transform(X_work)
        elif method_req in ('spectral', 'diffmap', 'diffusion', 'diffusion_map'):
            from sklearn.manifold import SpectralEmbedding
            n_neighbors = int(max(8, min(30, len(X_work) - 1))) if len(X_work) > 2 else 1
            emb = SpectralEmbedding(
                n_components=n_components,
                n_neighbors=n_neighbors,
                affinity='nearest_neighbors',
                random_state=random_state,
            ).fit_transform(X_work)
            method_used = 'spectral'
        elif method_req == 'umap':
            import umap
            n_neighbors = int(max(8, min(30, len(X_work) - 1))) if len(X_work) > 2 else 2
            reducer = umap.UMAP(
                n_components=n_components,
                n_neighbors=n_neighbors,
                min_dist=0.15,
                metric='euclidean',
                random_state=random_state,
                transform_seed=random_state,
            )
            emb = reducer.fit_transform(X_work)
        elif method_req == 'phate':
            import phate
            ph = phate.PHATE(
                n_components=n_components,
                knn=int(max(8, min(30, len(X_work) - 1))) if len(X_work) > 2 else 2,
                decay=40,
                t='auto',
                random_state=random_state,
                verbose=False,
            )
            emb = ph.fit_transform(X_work)
        else:
            raise ValueError(f'Unknown embedding method: {method_req}')
    except Exception as e:
        print(f'[plot_trajectory_decomposition] embedding method={method_req} failed: {e}. Falling back to PCA.')
        method_used = 'pca'
        emb = PCA(n_components=n_components, random_state=random_state).fit_transform(X_work)

    return np.asarray(emb, dtype=np.float32), method_used


def plot_trajectory_decomposition(
    trainer: FlowBoxTrainer,
    data_ctrl: np.ndarray,
    cond_emb: np.ndarray = None,
    data_pert: np.ndarray = None,
    save_path: str = 'viz_06_trajectory_decomposition.png',
    n_cells: int = 5,
    n_steps: int = 30,
    embed_method: str = 'spectral',
    projection_dims: int = 2,
    max_background: int = 1200,
    seed: int = 42,
):
    """
    轨迹分解可视化（升级版）
    ----------------------
    关键改动：
    1) 分解始终在原始 gene space 完成：v_total = v_base + v_guided_extra
    2) 可视化阶段支持 2D / 3D 投影
    3) 支持 PCA / spectral(diffmap 近似) / UMAP / PHATE
    4) 背景点与轨迹点一起嵌入，避免“先 fit 再 transform”带来的方法限制
    """
    from sklearn.decomposition import PCA
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    def _select_diverse_indices(data, n_select, seed=42):
        n = len(data)
        if n <= n_select:
            return np.arange(n)
        rng = np.random.RandomState(seed)
        pool = np.arange(n)
        if n > 1024:
            pool = np.sort(rng.choice(n, size=1024, replace=False))
        X = np.asarray(data[pool], dtype=np.float32)
        n_comp = max(1, min(8, X.shape[0] - 1, X.shape[1]))
        rep = PCA(n_components=n_comp).fit_transform(X) if n_comp >= 1 else X[:, :1]
        center = rep.mean(axis=0, keepdims=True)
        first = int(np.argmax(np.linalg.norm(rep - center, axis=1)))
        selected = [first]
        min_dist = np.linalg.norm(rep - rep[first], axis=1)
        while len(selected) < min(n_select, len(pool)):
            nxt = int(np.argmax(min_dist))
            if nxt in selected:
                break
            selected.append(nxt)
            min_dist = np.minimum(min_dist, np.linalg.norm(rep - rep[nxt], axis=1))
        return np.sort(pool[np.asarray(selected, dtype=np.int64)])

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    projection_dims = 3 if int(projection_dims) >= 3 else 2

    data_ctrl = np.asarray(data_ctrl, dtype=np.float32)
    data_pert = None if data_pert is None else np.asarray(data_pert, dtype=np.float32)
    if cond_emb is not None:
        cond_emb = np.asarray(cond_emb, dtype=np.float32)

    cell_indices = _select_diverse_indices(data_ctrl, n_cells, seed=seed)
    n_cells = len(cell_indices)
    dir_w = _get_direction_weight_from_params(trainer.model, trainer._params)

    cell_records = []
    traj_stack_parts = []

    for plot_idx, cell_idx in enumerate(cell_indices):
        x_curr = jnp.asarray(data_ctrl[cell_idx:cell_idx+1], dtype=jnp.float32)

        if cond_emb is None:
            cond = jnp.zeros((1, trainer.model.condition_dim), dtype=jnp.float32)
        else:
            if cond_emb.ndim == 1:
                cond = jnp.asarray(cond_emb[None, :], dtype=jnp.float32)
            elif cond_emb.shape[0] == 1:
                cond = jnp.asarray(cond_emb[:1], dtype=jnp.float32)
            elif cond_emb.shape[0] == len(data_ctrl):
                cond = jnp.asarray(cond_emb[cell_idx:cell_idx+1], dtype=jnp.float32)
            else:
                cond = jnp.asarray(cond_emb[:1], dtype=jnp.float32)

        gene_states = [np.asarray(x_curr[0], dtype=np.float32)]
        v_base_norms = []
        v_grad_norms = []
        contribution_ratios = []
        phi_vals = []

        for step in range(n_steps):
            denom = max(1, n_steps - 1)
            t_val = jnp.array([step / denom], dtype=jnp.float32)
            v, components = trainer.model.apply(
                {'params': _get_model_params(trainer)},
                x_curr, t_val, cond,
                training=False,
                return_components=True,
            )

            vb_key = 'v_base_gene' if 'v_base_gene' in components else 'v_base'
            vg_key = 'v_guidance_gene' if 'v_guidance_gene' in components else 'grad_phi'
            vb_norm = float(jnp.linalg.norm(components[vb_key]))
            if vg_key == 'v_guidance_gene':
                vg_norm = float(jnp.linalg.norm(components[vg_key]))
                ratio_val = float(np.asarray(components.get('guidance_ratio', jnp.array([0.0]))).reshape(-1)[0])
            else:
                vg_norm = float(jnp.linalg.norm(dir_w * components[vg_key]))
                ratio_val = vg_norm / (vb_norm + vg_norm + 1e-10)

            v_base_norms.append(vb_norm)
            v_grad_norms.append(vg_norm)
            contribution_ratios.append(ratio_val)
            phi_vals.append(_to_scalar(components.get('phi', jnp.array([0.0]))))

            x_curr = x_curr + (1.0 / max(1, n_steps)) * v
            gene_states.append(np.asarray(x_curr[0], dtype=np.float32))

        gene_states = np.asarray(gene_states, dtype=np.float32)
        traj_stack_parts.append(gene_states)
        cell_records.append({
            'cell_index': int(cell_idx),
            'gene_states': gene_states,
            'v_base_norms': np.asarray(v_base_norms, dtype=np.float32),
            'v_grad_norms': np.asarray(v_grad_norms, dtype=np.float32),
            'contribution_ratios': np.asarray(contribution_ratios, dtype=np.float32),
            'phi_vals': np.asarray(phi_vals, dtype=np.float32),
        })

    bg_ctrl = _subsample(data_ctrl, max_background, rng_seed=seed)
    bg_pert = None
    if data_pert is not None and len(data_pert) > 0:
        bg_pert = _subsample(data_pert, max(256, max_background // 2), rng_seed=seed + 17)

    parts = []
    offsets = {}
    start = 0
    parts.append(bg_ctrl)
    offsets['bg_ctrl'] = (start, start + len(bg_ctrl))
    start += len(bg_ctrl)

    if bg_pert is not None:
        parts.append(bg_pert)
        offsets['bg_pert'] = (start, start + len(bg_pert))
        start += len(bg_pert)
    else:
        offsets['bg_pert'] = (start, start)

    traj_concat = np.concatenate(traj_stack_parts, axis=0) if traj_stack_parts else np.zeros((0, data_ctrl.shape[1]), dtype=np.float32)
    parts.append(traj_concat)
    offsets['traj_concat'] = (start, start + len(traj_concat))

    embed_input = np.concatenate(parts, axis=0)
    embed_coords, method_used = _compute_highdim_embedding(
        embed_input,
        method=embed_method,
        n_components=projection_dims,
        random_state=seed,
    )

    bg_ctrl_coords = embed_coords[offsets['bg_ctrl'][0]:offsets['bg_ctrl'][1]]
    bg_pert_coords = embed_coords[offsets['bg_pert'][0]:offsets['bg_pert'][1]]
    traj_coords_all = embed_coords[offsets['traj_concat'][0]:offsets['traj_concat'][1]]

    cursor = 0
    for rec in cell_records:
        n_pts = rec['gene_states'].shape[0]
        rec['coords'] = traj_coords_all[cursor:cursor + n_pts]
        cursor += n_pts

    fig = plt.figure(figsize=(4.8 * n_cells, 10.2))
    time_colors = plt.cm.viridis(np.linspace(0, 1, n_steps + 1))

    for plot_idx, rec in enumerate(cell_records):
        coords = rec['coords']
        mean_ratio = float(np.mean(rec['contribution_ratios'])) if len(rec['contribution_ratios']) > 0 else 0.0

        if projection_dims == 3:
            ax_traj = fig.add_subplot(2, n_cells, plot_idx + 1, projection='3d')
            if len(bg_ctrl_coords) > 0:
                ax_traj.scatter(bg_ctrl_coords[:, 0], bg_ctrl_coords[:, 1], bg_ctrl_coords[:, 2],
                                s=7, alpha=0.10, c='lightgray', depthshade=False)
            if len(bg_pert_coords) > 0:
                ax_traj.scatter(bg_pert_coords[:, 0], bg_pert_coords[:, 1], bg_pert_coords[:, 2],
                                s=7, alpha=0.08, c='#FFCC80', depthshade=False)

            ax_traj.plot(coords[:, 0], coords[:, 1], coords[:, 2], color='#1f77b4', linewidth=1.8, alpha=0.85)
            ax_traj.scatter(coords[:, 0], coords[:, 1], coords[:, 2], c=np.linspace(0, 1, len(coords)), cmap='viridis', s=16)
            ax_traj.scatter(coords[0, 0], coords[0, 1], coords[0, 2], c='green', s=70, marker='o', depthshade=False)
            ax_traj.scatter(coords[-1, 0], coords[-1, 1], coords[-1, 2], c='red', s=85, marker='*', depthshade=False)

            arrow_stride = max(1, len(coords) // 6)
            for ai in range(0, len(coords) - 1, arrow_stride):
                d = coords[ai + 1] - coords[ai]
                ax_traj.quiver(coords[ai, 0], coords[ai, 1], coords[ai, 2],
                               d[0], d[1], d[2],
                               length=1.0, normalize=False,
                               color=time_colors[min(ai, len(time_colors)-1)], linewidth=1.0, alpha=0.9)

            ax_traj.set_xlabel('C1')
            ax_traj.set_ylabel('C2')
            ax_traj.set_zlabel('C3')
        else:
            ax_traj = fig.add_subplot(2, n_cells, plot_idx + 1)
            if len(bg_ctrl_coords) > 0:
                ax_traj.scatter(bg_ctrl_coords[:, 0], bg_ctrl_coords[:, 1], s=8, alpha=0.10, c='lightgray')
            if len(bg_pert_coords) > 0:
                ax_traj.scatter(bg_pert_coords[:, 0], bg_pert_coords[:, 1], s=8, alpha=0.08, c='#FFCC80')
            for i in range(len(coords) - 1):
                ax_traj.plot(coords[i:i+2, 0], coords[i:i+2, 1], '-', color=time_colors[i], linewidth=2.0)
            ax_traj.scatter(coords[0, 0], coords[0, 1], c='green', s=80, marker='o', zorder=5)
            ax_traj.scatter(coords[-1, 0], coords[-1, 1], c='red', s=90, marker='*', zorder=5)
            ax_traj.set_xlabel('C1')
            ax_traj.set_ylabel('C2')

        ax_traj.set_title(
            f"Cell {rec['cell_index']} | ratio={mean_ratio:.1%}",
            fontsize=10,
            fontweight='bold'
        )

        ax_contrib = fig.add_subplot(2, n_cells, n_cells + plot_idx + 1)
        steps = np.arange(len(rec['v_base_norms']))
        ax_contrib.fill_between(steps, 0, rec['v_base_norms'],
                                alpha=0.60, color='#42A5F5', label='base (gene space)')
        ax_contrib.fill_between(steps, rec['v_base_norms'],
                                rec['v_base_norms'] + rec['v_grad_norms'],
                                alpha=0.65, color='#EF5350', label='guided extra (gene space)')
        ax_contrib.set_title(f"Contrib {mean_ratio:.1%} (w={dir_w:.3f})", fontsize=10, fontweight='bold')
        ax_contrib.set_xlabel('Step')
        ax_contrib.set_ylabel('|v|')

        ax_phi = ax_contrib.twinx()
        ax_phi.plot(steps, rec['phi_vals'], color='#263238', linewidth=1.2, linestyle='--', alpha=0.75)
        ax_phi.set_ylabel('Phi', color='#263238')
        ax_phi.tick_params(axis='y', labelsize=8)
        ax_contrib.legend(fontsize=8, loc='upper right')

    fig.suptitle(
        'FlowBox: Trajectory Decomposition in Gene Space\n'
        f'Embedding={method_used.upper()} | Projection={projection_dims}D | '
        'Blue = base gene velocity | Red = guidance extra gene velocity',
        fontsize=14,
        fontweight='bold'
    )
    plt.tight_layout()

    mat_path = save_path.replace('.png', '.mat')
    mat_data = {
        'direction_weight': np.asarray([dir_w], dtype=np.float32),
        'n_cells': np.asarray([n_cells], dtype=np.int32),
        'n_steps': np.asarray([n_steps], dtype=np.int32),
        'projection_dims': np.asarray([projection_dims], dtype=np.int32),
        'embedding_method': np.array([method_used], dtype=object),
        'cell_indices': np.asarray(cell_indices, dtype=np.int64),
        'bg_ctrl_coords': np.asarray(bg_ctrl_coords, dtype=np.float32),
        'bg_pert_coords': np.asarray(bg_pert_coords, dtype=np.float32),
    }
    for k, rec in enumerate(cell_records, start=1):
        mat_data[f'cell{k}_index'] = int(rec['cell_index'])
        mat_data[f'cell{k}_gene_states'] = np.asarray(rec['gene_states'], dtype=np.float32)
        mat_data[f'cell{k}_coords'] = np.asarray(rec['coords'], dtype=np.float32)
        mat_data[f'cell{k}_v_base'] = np.asarray(rec['v_base_norms'], dtype=np.float32)
        mat_data[f'cell{k}_v_grad'] = np.asarray(rec['v_grad_norms'], dtype=np.float32)
        mat_data[f'cell{k}_ratio'] = np.asarray(rec['contribution_ratios'], dtype=np.float32)
        mat_data[f'cell{k}_phi'] = np.asarray(rec['phi_vals'], dtype=np.float32)
    savemat(mat_path, mat_data)
    print(f"  MAT saved: {mat_path}")

    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_trajectory_on_landscape(
    trainer: FlowBoxTrainer,
    data_ctrl: np.ndarray,
    data_pert: np.ndarray = None,
    initial_params: dict = None,
    save_path: str = 'viz_09_trajectory_landscape.png',
    n_grid: int = 40,
    n_trajectories: int = 8,
    n_steps: int = 30,
):
    from sklearn.decomposition import PCA

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    fig = plt.figure(figsize=(22, 10))

    if data_pert is not None:
        combined = np.vstack([_subsample(data_ctrl, VIZ_MAX_POINTS),
                              _subsample(data_pert, VIZ_MAX_POINTS)])
    else:
        combined = _subsample(data_ctrl, VIZ_MAX_POINTS)

    pca = PCA(n_components=2)
    pca.fit(combined)
    ctrl_2d = pca.transform(_subsample(data_ctrl, VIZ_MAX_POINTS))

    x_min, x_max = ctrl_2d[:, 0].min() - 2, ctrl_2d[:, 0].max() + 2
    y_min, y_max = ctrl_2d[:, 1].min() - 2, ctrl_2d[:, 1].max() + 2
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, n_grid),
        np.linspace(y_min, y_max, n_grid)
    )
    grid_2d = np.column_stack([xx.ravel(), yy.ravel()])
    grid_gene = pca.inverse_transform(grid_2d)

    def compute_phi_grid(params):
        phi_values = []
        for i in range(0, len(grid_gene), 100):
            batch_x = jnp.array(grid_gene[i:i+100])
            bs = batch_x.shape[0]
            cond_dummy = jnp.zeros((bs, trainer.model.condition_dim))
            t_val = jnp.full(bs, 0.5)
            _, components = trainer.model.apply(
                {'params': params},
                batch_x, t_val, cond_dummy,
                training=False,
                return_components=True
            )
            phi_values.append(np.array(components['phi']))
        return np.concatenate(phi_values).reshape(n_grid, n_grid)

    phi_grid = compute_phi_grid(_get_model_params(trainer))

    def compute_trajectory_with_phi(start_idx):
        x_curr = jnp.array(data_ctrl[start_idx:start_idx+1])
        cond = jnp.zeros((1, trainer.model.condition_dim))

        positions_2d = []
        phi_along = []
        v_base_norms = []
        v_grad_norms = []

        dir_w = _get_direction_weight_from_params(trainer.model, trainer._params)

        for step in range(n_steps + 1):
            t_val = jnp.array([step / n_steps])

            _, components = trainer.model.apply(
                {'params': _get_model_params(trainer)},
                x_curr, t_val, cond,
                training=False,
                return_components=True
            )

            pos_2d = pca.transform(np.array(x_curr))[0]
            positions_2d.append(pos_2d)
            phi_along.append(float(components['phi']))

            vb = float(jnp.linalg.norm(components['v_base']))
            vg = float(jnp.linalg.norm(dir_w * components['grad_phi']))
            v_base_norms.append(vb)
            v_grad_norms.append(vg)

            if step < n_steps:
                v, _ = trainer.model.apply(
                    {'params': _get_model_params(trainer)},
                    x_curr, t_val, cond,
                    training=False,
                    return_components=True
                )
                x_curr = x_curr + (1.0 / n_steps) * v

        return {
            'pos_2d': np.array(positions_2d),
            'phi': np.array(phi_along),
            'v_base': np.array(v_base_norms),
            'v_grad': np.array(v_grad_norms),
        }

    traj_indices = np.random.choice(len(data_ctrl), min(n_trajectories, len(data_ctrl)), replace=False)
    trajectories = [compute_trajectory_with_phi(idx) for idx in traj_indices]

    ax1 = fig.add_subplot(1, 3, 1, projection='3d')
    ax1.plot_surface(xx, yy, phi_grid, cmap=FLOWBOX_CMAP,
                     alpha=0.5, linewidth=0.1, edgecolor='gray')

    colors_traj = plt.cm.Set1(np.linspace(0, 1, len(trajectories)))
    for ti, traj in enumerate(trajectories):
        pos = traj['pos_2d']
        phi = traj['phi']

        for j in range(len(pos) - 1):
            alpha = 0.3 + 0.7 * (j / len(pos))
            ax1.plot(pos[j:j+2, 0], pos[j:j+2, 1], phi[j:j+2],
                     color=colors_traj[ti], linewidth=2.5, alpha=alpha)

        ax1.scatter(*pos[0], phi[0], c='green', s=80, marker='o',
                    zorder=10, edgecolors='black', linewidths=1)
        ax1.scatter(*pos[-1], phi[-1], c='red', s=120, marker='*',
                    zorder=10, edgecolors='black', linewidths=1)

    z_floor = phi_grid.min() - 0.5
    ax1.scatter(ctrl_2d[:, 0], ctrl_2d[:, 1], zs=z_floor,
                c=HEALTH_COLOR, s=5, alpha=0.3, label='Control')
    if data_pert is not None:
        pert_2d = pca.transform(_subsample(data_pert, VIZ_MAX_POINTS))
        ax1.scatter(pert_2d[:, 0], pert_2d[:, 1], zs=z_floor,
                    c=DISEASE_COLOR, s=5, alpha=0.3, label='Perturbed')

    ax1.set_xlabel('PC1', fontsize=10)
    ax1.set_ylabel('PC2', fontsize=10)
    ax1.set_zlabel('Phi (Potential)', fontsize=10)
    ax1.set_title('Cell Trajectories on\nPotential Landscape',
                  fontsize=13, fontweight='bold')
    ax1.view_init(elev=25, azim=45)
    ax1.legend(fontsize=8, loc='upper left')

    ax2 = fig.add_subplot(1, 3, 2)
    contour = ax2.contourf(xx, yy, phi_grid, levels=30, cmap=FLOWBOX_CMAP, alpha=0.6)
    ax2.contour(xx, yy, phi_grid, levels=15, colors='gray', linewidths=0.5, alpha=0.5)
    plt.colorbar(contour, ax=ax2, label='Phi(z,t)')

    for ti, traj in enumerate(trajectories):
        pos = traj['pos_2d']
        for j in range(len(pos) - 1):
            t_ratio = j / max(1, (len(pos) - 1))
            color = plt.cm.plasma(t_ratio)
            ax2.plot(pos[j:j+2, 0], pos[j:j+2, 1], '-',
                     color=color, linewidth=2.5, alpha=0.8)

        if len(pos) >= 2:
            ax2.annotate('', xy=pos[-1], xytext=pos[-2],
                         arrowprops=dict(arrowstyle='->', color=colors_traj[ti], lw=2))

        ax2.scatter(*pos[0], c='green', s=80, marker='o',
                    zorder=10, edgecolors='black')
        ax2.scatter(*pos[-1], c='red', s=100, marker='*',
                    zorder=10, edgecolors='black')

    ax2.scatter(ctrl_2d[:, 0], ctrl_2d[:, 1], c=HEALTH_COLOR,
                s=8, alpha=0.3, label='Control')
    if data_pert is not None:
        pert_2d = pca.transform(_subsample(data_pert, VIZ_MAX_POINTS))
        ax2.scatter(pert_2d[:, 0], pert_2d[:, 1], c=DISEASE_COLOR,
                    s=8, alpha=0.3, label='Perturbed')

    ax2.set_xlabel('PC1', fontsize=11)
    ax2.set_ylabel('PC2', fontsize=11)
    ax2.set_title('Top View: Trajectories on\nPotential Contour Map',
                  fontsize=13, fontweight='bold')
    ax2.legend(fontsize=8)

    sm = plt.cm.ScalarMappable(cmap='plasma', norm=plt.Normalize(0, 1))
    cbar2 = plt.colorbar(sm, ax=ax2, orientation='horizontal',
                         pad=0.12, aspect=30, shrink=0.8)
    cbar2.set_label('Time (t=0 start -> t=1 end)', fontsize=9)

    ax3 = fig.add_subplot(1, 3, 3)
    ax3b = ax3.twinx()

    time_axis = np.linspace(0, 1, n_steps + 1)

    for ti, traj in enumerate(trajectories):
        ax3.plot(time_axis, traj['phi'], '-', color=colors_traj[ti],
                 linewidth=2, alpha=0.7)

    all_phi = np.array([t['phi'] for t in trajectories])
    mean_phi = all_phi.mean(axis=0)
    std_phi = all_phi.std(axis=0)
    ax3.plot(time_axis, mean_phi, 'k-', linewidth=3, label='Mean Phi')
    ax3.fill_between(time_axis, mean_phi - std_phi, mean_phi + std_phi,
                     color='gray', alpha=0.2, label='Std')

    all_contrib = []
    for traj in trajectories:
        total = traj['v_base'] + traj['v_grad'] + 1e-10
        contrib = traj['v_grad'] / total
        all_contrib.append(contrib)
    mean_contrib = np.array(all_contrib).mean(axis=0)
    ax3b.fill_between(time_axis, 0, mean_contrib * 100,
                      color=DISEASE_COLOR, alpha=0.15, label='Potential contribution %')
    ax3b.plot(time_axis, mean_contrib * 100, '--', color=DISEASE_COLOR,
              alpha=0.5, linewidth=1.5)
    ax3b.set_ylabel('Potential Contribution (%)', fontsize=10, color=DISEASE_COLOR)
    ax3b.set_ylim(0, max(mean_contrib.max() * 100 * 2, 5))

    ax3.set_xlabel('Time (t)', fontsize=11)
    ax3.set_ylabel('Potential Phi(z,t)', fontsize=11)
    ax3.set_title('Potential Along Trajectories\n+ Field Contribution',
                  fontsize=13, fontweight='bold')
    ax3.legend(fontsize=8, loc='upper left')
    ax3b.legend(fontsize=8, loc='upper right')

    fig.suptitle(
        'FlowBox: Cell Trajectories on Potential Energy Landscape\n'
        'Cells evolve along learned valleys, guided by bounded learned w*grad_Phi',
        fontsize=15, fontweight='bold'
    )
    plt.tight_layout()

    mat_path = save_path.replace('.png', '.mat')
    mat_data = {
        'xx': xx, 'yy': yy, 'phi_grid': phi_grid,
        'ctrl_2d': ctrl_2d,
        'n_trajectories': len(trajectories), 'n_steps': n_steps,
    }
    if data_pert is not None:
        mat_data['pert_2d'] = pca.transform(_subsample(data_pert, VIZ_MAX_POINTS))
    for ti, traj in enumerate(trajectories):
        mat_data[f'traj{ti+1}_pos'] = traj['pos_2d']
        mat_data[f'traj{ti+1}_phi'] = traj['phi']
        mat_data[f'traj{ti+1}_v_base'] = traj['v_base']
        mat_data[f'traj{ti+1}_v_grad'] = traj['v_grad']
    savemat(mat_path, mat_data)
    print(f"  MAT saved: {mat_path}")

    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# =========================================================================
# 可视化 10: 细胞命运分叉图
# =========================================================================
def plot_cell_fate_bifurcation(
    trainer: FlowBoxTrainer,
    data_ctrl: np.ndarray,
    data_pert: np.ndarray = None,
    save_path: str = 'viz_10_cell_fate_bifurcation.png',
    n_source_cells: int = 200,
    n_steps: int = 50,
    n_noise_samples: int = 10,
):
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    fig = plt.figure(figsize=(22, 14))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

    pca = PCA(n_components=2)
    if data_pert is not None:
        pca.fit(np.vstack([_subsample(data_ctrl, VIZ_MAX_POINTS),
                           _subsample(data_pert, VIZ_MAX_POINTS)]))
    else:
        pca.fit(_subsample(data_ctrl, VIZ_MAX_POINTS))

    ctrl_2d = pca.transform(_subsample(data_ctrl, VIZ_MAX_POINTS))
    n_source = min(n_source_cells, len(data_ctrl))

    all_endpoints = []
    all_endpoints_2d = []
    all_startpoints_2d = []
    all_trajectories = []
    endpoint_phi = []

    for noise_idx in range(n_noise_samples):
        x_curr = jnp.array(data_ctrl[:n_source])

        noise_scale = 0.05 * jnp.std(x_curr)
        noise = noise_scale * jax.random.normal(
            jax.random.PRNGKey(noise_idx), x_curr.shape
        )
        x_curr = x_curr + noise

        cond = jnp.zeros((n_source, trainer.model.condition_dim))

        save_traj = (noise_idx < 3)
        if save_traj:
            traj_record = [pca.transform(np.array(x_curr))]

        for step in range(n_steps):
            t_val = jnp.full(n_source, step / n_steps)
            v = trainer.model.apply(
                {'params': _get_model_params(trainer)},
                x_curr, t_val, cond,
                training=False
            )
            x_curr = x_curr + (1.0 / n_steps) * v

            if save_traj and step % 5 == 0:
                traj_record.append(pca.transform(np.array(x_curr)))

        endpoints = np.array(x_curr)
        endpoints_2d = pca.transform(endpoints)
        all_endpoints.append(endpoints)
        all_endpoints_2d.append(endpoints_2d)

        if noise_idx == 0:
            all_startpoints_2d = pca.transform(np.array(data_ctrl[:n_source]))

        if save_traj:
            all_trajectories.append(np.array(traj_record))

        t_final = jnp.ones(n_source)
        _, comp = trainer.model.apply(
            {'params': _get_model_params(trainer)},
            x_curr, t_final, cond,
            training=False,
            return_components=True
        )
        endpoint_phi.append(np.array(comp['phi']))

    all_endpoints = np.vstack(all_endpoints)
    all_endpoints_2d = np.vstack(all_endpoints_2d)
    endpoint_phi = np.concatenate(endpoint_phi)

    n_fates = min(4, max(2, n_source // 50))
    kmeans = KMeans(n_clusters=n_fates, random_state=42, n_init=10)
    fate_labels = kmeans.fit_predict(all_endpoints_2d)
    fate_centers = kmeans.cluster_centers_

    fate_colors = ['#2196F3', '#F44336', '#4CAF50', '#FF9800', '#9C27B0']
    fate_names = [f'Fate {i+1}' for i in range(n_fates)]
    fate_probs = np.array([np.mean(fate_labels == i) for i in range(n_fates)])

    ax1 = fig.add_subplot(gs[0, 0])
    for fi in range(n_fates):
        mask = fate_labels == fi
        ax1.scatter(all_endpoints_2d[mask, 0], all_endpoints_2d[mask, 1],
                    c=fate_colors[fi], s=10, alpha=0.3,
                    label=f'{fate_names[fi]} ({fate_probs[fi]:.0%})')

    for fi in range(n_fates):
        ax1.scatter(*fate_centers[fi], c=fate_colors[fi], s=300,
                    marker='*', edgecolors='black', linewidths=2, zorder=10)
        ax1.annotate(f'{fate_names[fi]}\n{fate_probs[fi]:.0%}',
                     fate_centers[fi], fontsize=9, fontweight='bold',
                     ha='center', va='bottom',
                     bbox=dict(boxstyle='round,pad=0.3',
                               facecolor=fate_colors[fi], alpha=0.3))

    ax1.scatter(all_startpoints_2d[:, 0], all_startpoints_2d[:, 1],
                c='gray', s=20, marker='x', alpha=0.5, label='Start (ctrl)')

    ax1.set_xlabel('PC1', fontsize=11)
    ax1.set_ylabel('PC2', fontsize=11)
    ax1.set_title('Cell Fate Distribution\n(Endpoints clustered into fates)',
                  fontsize=12, fontweight='bold')
    ax1.legend(fontsize=8, loc='upper right')

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.pie(
        fate_probs, labels=fate_names,
        colors=fate_colors[:n_fates],
        autopct='%1.1f%%', startangle=90,
        textprops={'fontsize': 11, 'fontweight': 'bold'}
    )

    fate_phi_means = []
    for fi in range(n_fates):
        mask = fate_labels == fi
        phi_mean = endpoint_phi[mask].mean()
        fate_phi_means.append(phi_mean)

    info_text = "Mean Phi per fate:\n"
    for fi in range(n_fates):
        stability = "Stable" if fate_phi_means[fi] < np.median(fate_phi_means) else "Unstable"
        info_text += f"  {fate_names[fi]}: Phi={fate_phi_means[fi]:.2f} ({stability})\n"

    ax2.text(0, -1.4, info_text, ha='center', va='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8),
             family='monospace')

    ax2.set_title('Fate Probability\n& Stability Assessment',
                  fontsize=12, fontweight='bold')

    ax3 = fig.add_subplot(gs[0, 2])

    x_min = all_endpoints_2d[:, 0].min() - 2
    x_max = all_endpoints_2d[:, 0].max() + 2
    y_min = all_endpoints_2d[:, 1].min() - 2
    y_max = all_endpoints_2d[:, 1].max() + 2

    xx_fine, yy_fine = np.meshgrid(
        np.linspace(x_min, x_max, 30),
        np.linspace(y_min, y_max, 30)
    )
    grid_fine = np.column_stack([xx_fine.ravel(), yy_fine.ravel()])
    grid_gene_fine = pca.inverse_transform(grid_fine)

    phi_fine = []
    for i in range(0, len(grid_gene_fine), 100):
        bx = jnp.array(grid_gene_fine[i:i+100])
        bs = bx.shape[0]
        cd = jnp.zeros((bs, trainer.model.condition_dim))
        tv = jnp.full(bs, 0.5)
        _, comp = trainer.model.apply(
            {'params': _get_model_params(trainer)},
            bx, tv, cd, training=False, return_components=True
        )
        phi_fine.append(np.array(comp['phi']))
    phi_fine = np.concatenate(phi_fine).reshape(30, 30)

    ax3.contourf(xx_fine, yy_fine, phi_fine, levels=20, cmap=FLOWBOX_CMAP, alpha=0.4)
    ax3.contour(xx_fine, yy_fine, phi_fine, levels=10, colors='gray',
                linewidths=0.3, alpha=0.5)

    for traj_arr in all_trajectories:
        n_show = min(20, traj_arr.shape[1])
        for ci in range(n_show):
            cell_traj = traj_arr[:, ci, :]
            final_pos = cell_traj[-1]
            dists = np.linalg.norm(fate_centers - final_pos, axis=1)
            fate_idx = np.argmin(dists)

            ax3.plot(cell_traj[:, 0], cell_traj[:, 1], '-',
                     color=fate_colors[fate_idx], alpha=0.4, linewidth=1)
            ax3.scatter(*cell_traj[0], c='gray', s=15, marker='o',
                        zorder=5, alpha=0.5)

    for fi in range(n_fates):
        ax3.scatter(*fate_centers[fi], c=fate_colors[fi], s=200,
                    marker='*', edgecolors='black', linewidths=2, zorder=10)

    ax3.set_xlabel('PC1', fontsize=11)
    ax3.set_ylabel('PC2', fontsize=11)
    ax3.set_title('Trajectories to Fates\n(on potential contour)',
                  fontsize=12, fontweight='bold')

    ax4 = fig.add_subplot(gs[1, 0:2])

    time_snapshots = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    n_snap_cells = min(100, n_source)

    x_curr = jnp.array(data_ctrl[:n_snap_cells])
    cond = jnp.zeros((n_snap_cells, trainer.model.condition_dim))

    snapshot_data = {snap_t: None for snap_t in time_snapshots}

    for step in range(n_steps + 1):
        t_val_curr = step / n_steps

        for snap_t in time_snapshots:
            if abs(t_val_curr - snap_t) < 0.5 / n_steps:
                snapshot_data[snap_t] = pca.transform(np.array(x_curr))

        if step < n_steps:
            t_val = jnp.full(n_snap_cells, t_val_curr)
            v = trainer.model.apply(
                {'params': _get_model_params(trainer)},
                x_curr, t_val, cond, training=False
            )
            x_curr = x_curr + (1.0 / n_steps) * v

    snapshot_data[1.0] = pca.transform(np.array(x_curr))

    n_snaps = len(time_snapshots)
    x_spacing = 8

    for si, snap_t in enumerate(time_snapshots):
        snap_2d = snapshot_data[snap_t]
        if snap_2d is None:
            continue

        offset_x = si * x_spacing

        if si == len(time_snapshots) - 1:
            dists = np.linalg.norm(
                snap_2d[:, None, :] - fate_centers[None, :, :], axis=2
            )
            cell_fates = np.argmin(dists, axis=1)
            for fi in range(n_fates):
                mask = cell_fates == fi
                ax4.scatter(snap_2d[mask, 0] + offset_x, snap_2d[mask, 1],
                            c=fate_colors[fi], s=25, alpha=0.6)
        else:
            gray_val = 0.3 + 0.5 * (1 - si / n_snaps)
            ax4.scatter(snap_2d[:, 0] + offset_x, snap_2d[:, 1],
                        c=f'{gray_val:.1f}', s=15, alpha=0.5)

        ax4.text(offset_x + snap_2d[:, 0].mean(),
                 snap_2d[:, 1].min() - 1.5,
                 f't={snap_t:.1f}', ha='center', fontsize=10, fontweight='bold')

        if si < len(time_snapshots) - 1:
            next_snap = snapshot_data[time_snapshots[si + 1]]
            if next_snap is not None:
                for ci in range(0, n_snap_cells, max(1, n_snap_cells // 15)):
                    ax4.plot(
                        [snap_2d[ci, 0] + offset_x,
                         next_snap[ci, 0] + (si + 1) * x_spacing],
                        [snap_2d[ci, 1], next_snap[ci, 1]],
                        '-', color='gray', alpha=0.1, linewidth=0.5
                    )

    ax4.set_xlabel('PC1 (time-offset)', fontsize=11)
    ax4.set_ylabel('PC2', fontsize=11)
    ax4.set_title('Cell Fate Bifurcation Over Time\n'
                  '(Gray=undifferentiated -> Color=committed to fate)',
                  fontsize=12, fontweight='bold')
    ax4.set_yticks([])

    ax5 = fig.add_subplot(gs[1, 2])
    time_probs = {fi: [] for fi in range(n_fates)}
    entropy_over_time = []

    for snap_t in time_snapshots:
        snap_2d = snapshot_data[snap_t]
        if snap_2d is None:
            for fi in range(n_fates):
                time_probs[fi].append(1.0 / n_fates)
            entropy_over_time.append(np.log(n_fates))
            continue

        dists = np.linalg.norm(
            snap_2d[:, None, :] - fate_centers[None, :, :], axis=2
        )
        assignments = np.argmin(dists, axis=1)

        probs = []
        for fi in range(n_fates):
            p = np.mean(assignments == fi)
            time_probs[fi].append(p)
            probs.append(max(p, 1e-10))

        H = -sum(p * np.log(p) for p in probs)
        entropy_over_time.append(H)

    bottoms = np.zeros(len(time_snapshots))
    for fi in range(n_fates):
        vals = np.array(time_probs[fi])
        ax5.fill_between(time_snapshots, bottoms, bottoms + vals,
                         color=fate_colors[fi], alpha=0.7,
                         label=fate_names[fi])
        bottoms += vals

    ax5b = ax5.twinx()
    ax5b.plot(time_snapshots, entropy_over_time, 'k--', linewidth=2,
              label='Entropy (uncertainty)')
    ax5b.set_ylabel('Entropy H(fate)', fontsize=10)
    ax5b.legend(fontsize=8, loc='center right')

    ax5.set_xlabel('Time (t)', fontsize=11)
    ax5.set_ylabel('Fate Probability', fontsize=11)
    ax5.set_ylim(0, 1.05)
    ax5.set_title('Fate Commitment Over Time\n'
                  '(Entropy decreases = cells commit)',
                  fontsize=12, fontweight='bold')
    ax5.legend(fontsize=8, loc='upper left')

    fig.suptitle(
        'FlowBox: Cell Fate Bifurcation Analysis\n'
        'Cells diverge into distinct fates guided by the learned potential landscape',
        fontsize=14, fontweight='bold'
    )

    mat_path = save_path.replace('.png', '.mat')
    mat_data = {
        'all_endpoints_2d': all_endpoints_2d,
        'all_startpoints_2d': all_startpoints_2d,
        'endpoint_phi': endpoint_phi,
        'fate_labels': fate_labels,
        'fate_centers': fate_centers,
        'fate_probs': fate_probs,
        'fate_phi_means': np.array(fate_phi_means),
        'n_fates': n_fates,
        'time_snapshots': np.array(time_snapshots),
        'entropy_over_time': np.array(entropy_over_time),
    }
    for fi in range(n_fates):
        mat_data[f'fate{fi+1}_prob_over_time'] = np.array(time_probs[fi])
    for snap_t in time_snapshots:
        if snapshot_data.get(snap_t) is not None:
            key = f'snapshot_t{snap_t:.1f}'.replace('.', 'p')
            mat_data[key] = snapshot_data[snap_t]
    savemat(mat_path, mat_data)
    print(f"  MAT saved: {mat_path}")

    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_on_off_trajectory_compare_annotated(
    trainer_enabled,
    trainer_disabled,
    data_ctrl,
    data_pert=None,
    save_path='viz_11_on_off_trajectory_compare_annotated.png',
    n_cells=80,
    n_steps=24,
    middle_start_frac=0.35,
    middle_end_frac=0.65,
    focus_keep_frac=0.60,
    min_focus_cells=18,
    seed=42,
):
    """
    改良版 ON/OFF 中间方向一致性对照图
    ------------------------------------------------
    目标：
    1) 避免少数 outlier 把坐标轴撑爆
    2) 只在“中间主团块”里比较方向一致性
    3) 在图上直观标出：
       - 中间区域
       - 局部小箭头
       - 平均主方向箭头
       - coherence 分数
       - 局部放大 inset
    """
    from sklearn.decomposition import PCA
    from matplotlib.patches import Ellipse
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    import matplotlib.patheffects as pe

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None

    # ---------------------------
    # 1) 采样起始细胞
    # ---------------------------
    rng = np.random.RandomState(seed)
    n_cells = min(int(n_cells), len(data_ctrl))
    if n_cells <= 0:
        raise ValueError("n_cells must be positive")

    idx = np.arange(len(data_ctrl))
    if len(idx) > n_cells:
        idx = rng.choice(idx, size=n_cells, replace=False)
        idx.sort()

    x0 = np.asarray(data_ctrl[idx], dtype=np.float32)

    # ---------------------------
    # 2) PCA（只用于可视化）
    # ---------------------------
    if data_pert is not None:
        fit_data = np.vstack([
            _subsample(np.asarray(data_ctrl, dtype=np.float32), min(VIZ_MAX_POINTS, len(data_ctrl))),
            _subsample(np.asarray(data_pert, dtype=np.float32), min(VIZ_MAX_POINTS, len(data_pert))),
        ])
    else:
        fit_data = _subsample(np.asarray(data_ctrl, dtype=np.float32), min(VIZ_MAX_POINTS, len(data_ctrl)))

    pca = PCA(n_components=2)
    pca.fit(fit_data)

    # ---------------------------
    # 3) rollout 到 PCA 轨迹
    # ---------------------------
    def _rollout_2d(trainer):
        x = jnp.array(x0)
        cond = jnp.zeros((x.shape[0], trainer.model.condition_dim), dtype=jnp.float32)
        traj = [pca.transform(np.asarray(x, dtype=np.float32))]

        for step in range(n_steps):
            t = jnp.full((x.shape[0],), step / float(n_steps), dtype=jnp.float32)
            v = trainer.model.apply(
                {'params': _get_model_params(trainer)},
                x, t, cond,
                training=False
            )
            x = x + (1.0 / n_steps) * v
            traj.append(pca.transform(np.asarray(x, dtype=np.float32)))

        return np.asarray(traj, dtype=np.float32)  # [T+1, N, 2]

    traj_off = _rollout_2d(trainer_disabled)
    traj_on = _rollout_2d(trainer_enabled)

    # ---------------------------
    # 4) 定义中间时间窗
    # ---------------------------
    t0 = max(1, int(np.floor(n_steps * middle_start_frac)))
    t1 = min(n_steps - 1, int(np.ceil(n_steps * middle_end_frac)))
    if t1 <= t0:
        t0, t1 = max(1, n_steps // 3), min(n_steps - 1, 2 * n_steps // 3)

    # 每个细胞在中间窗口的“中心位置”
    off_mid_center = traj_off[t0:t1+1].mean(axis=0)   # [N, 2]
    on_mid_center = traj_on[t0:t1+1].mean(axis=0)     # [N, 2]
    joint_mid_center = 0.5 * (off_mid_center + on_mid_center)

    # ---------------------------
    # 5) 只保留“中间主团块”里的细胞
    #    防止远端 trajectory 把 coherence 搞乱
    # ---------------------------
    robust_center = np.median(joint_mid_center, axis=0)
    d = np.linalg.norm(joint_mid_center - robust_center[None, :], axis=1)

    keep_k = max(min_focus_cells, int(np.ceil(len(d) * float(focus_keep_frac))))
    keep_k = min(keep_k, len(d))
    keep_idx = np.argsort(d)[:keep_k]
    keep_mask = np.zeros(len(d), dtype=bool)
    keep_mask[keep_idx] = True

    # 聚焦区域所有点（ON + OFF 的中间窗口）
    focus_pts = np.vstack([
        traj_off[t0:t1+1, keep_mask, :].reshape(-1, 2),
        traj_on[t0:t1+1, keep_mask, :].reshape(-1, 2),
    ])

    focus_center = np.median(focus_pts, axis=0)

    # 椭圆范围（稳健协方差近似）
    if len(focus_pts) >= 3:
        cov = np.cov(focus_pts.T)
    else:
        cov = np.eye(2, dtype=np.float32)

    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]

    ellipse_width = 3.0 * np.sqrt(max(vals[0], 1e-8))
    ellipse_height = 3.0 * np.sqrt(max(vals[1], 1e-8))
    ellipse_angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))

    # 聚焦区域坐标范围（用于 inset）
    fx0, fx1 = np.quantile(focus_pts[:, 0], [0.02, 0.98])
    fy0, fy1 = np.quantile(focus_pts[:, 1], [0.02, 0.98])
    fmx = 0.18 * max(1e-6, fx1 - fx0)
    fmy = 0.18 * max(1e-6, fy1 - fy0)
    focus_xlim = (fx0 - fmx, fx1 + fmx)
    focus_ylim = (fy0 - fmy, fy1 + fmy)

    # ---------------------------
    # 6) 全局坐标轴范围：用分位数裁掉极端 outlier
    # ---------------------------
    all_pts = np.vstack([
        traj_off.reshape(-1, 2),
        traj_on.reshape(-1, 2),
    ])
    x0_q, x1_q = np.quantile(all_pts[:, 0], [0.01, 0.99])
    y0_q, y1_q = np.quantile(all_pts[:, 1], [0.01, 0.99])
    mx = 0.08 * max(1e-6, x1_q - x0_q)
    my = 0.10 * max(1e-6, y1_q - y0_q)
    main_xlim = (x0_q - mx, x1_q + mx)
    main_ylim = (y0_q - my, y1_q + my)

    # ---------------------------
    # 7) coherence 和主方向
    # ---------------------------
    def _direction_stats(traj):
        # 中间窗口里的局部方向
        dirs = traj[t0+1:t1+1, keep_mask, :] - traj[t0:t1, keep_mask, :]
        dirs = dirs.reshape(-1, 2)
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        valid = (norms[:, 0] > 1e-8)
        dirs = dirs[valid]
        norms = norms[valid]
        if len(dirs) == 0:
            return {
                'coherence': 0.0,
                'mean_dir': np.array([1.0, 0.0], dtype=np.float32),
                'arrow_start': focus_center,
                'mid_step': (t0 + t1) // 2,
            }

        unit = dirs / norms
        mean_dir = unit.mean(axis=0)
        mean_norm = np.linalg.norm(mean_dir)
        coherence = float(mean_norm)
        if mean_norm < 1e-8:
            mean_dir = np.array([1.0, 0.0], dtype=np.float32)
        else:
            mean_dir = mean_dir / mean_norm

        return {
            'coherence': coherence,
            'mean_dir': mean_dir.astype(np.float32),
            'arrow_start': focus_center.astype(np.float32),
            'mid_step': (t0 + t1) // 2,
        }

    stats_off = _direction_stats(traj_off)
    stats_on = _direction_stats(traj_on)

    # ---------------------------
    # 8) 绘图
    # ---------------------------
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharex=True, sharey=True)

    def _draw_panel(ax, traj, stats, title, color_main):
        # 所有轨迹：浅灰，提供全局背景
        for i in range(traj.shape[1]):
            ax.plot(
                traj[:, i, 0], traj[:, i, 1],
                color='lightgray', alpha=0.35, linewidth=1.2, zorder=1
            )

        # 中间主团块内的细胞：高亮
        for i in np.where(keep_mask)[0]:
            ax.plot(
                traj[:, i, 0], traj[:, i, 1],
                color=color_main, alpha=0.60, linewidth=1.6, zorder=2
            )
            ax.scatter(traj[0, i, 0], traj[0, i, 1], s=12, c='royalblue', alpha=0.65, zorder=3)
            ax.scatter(traj[-1, i, 0], traj[-1, i, 1], s=12, c='red', alpha=0.70, zorder=3)

        # 中间窗口的局部小箭头
        mid_step = stats['mid_step']
        arrow_scale = 1.8
        for i in np.where(keep_mask)[0]:
            p = traj[mid_step, i]
            q = traj[mid_step + 1, i]
            d = (q - p) * arrow_scale
            ax.arrow(
                p[0], p[1], d[0], d[1],
                head_width=0.18, head_length=0.22,
                fc='black', ec='black',
                alpha=0.70, linewidth=0.9,
                length_includes_head=True,
                zorder=4
            )

        # 中间主团块虚线椭圆
        ell = Ellipse(
            xy=focus_center,
            width=ellipse_width,
            height=ellipse_height,
            angle=ellipse_angle,
            fill=False,
            linestyle='--',
            linewidth=2.2,
            edgecolor='darkorange',
            alpha=0.95,
            zorder=5
        )
        ax.add_patch(ell)

        # 平均主方向箭头
        center = stats['arrow_start']
        mean_dir = stats['mean_dir']
        arrow_len = 2.2
        ax.arrow(
            center[0], center[1],
            mean_dir[0] * arrow_len,
            mean_dir[1] * arrow_len,
            head_width=0.35, head_length=0.42,
            fc='darkorange', ec='darkorange',
            linewidth=2.8,
            alpha=0.95,
            length_includes_head=True,
            zorder=6
        )

        # 文本说明
        desc = 'middle directions more consistent' if stats['coherence'] >= 0.18 else 'middle directions more scattered'
        txt = ax.annotate(
            f'{desc}\ncoherence={stats["coherence"]:.2f}',
            xy=(center[0], center[1]),
            xytext=(center[0] + 2.8, center[1] + 1.8),
            arrowprops=dict(arrowstyle='->', color='darkorange', lw=1.8),
            fontsize=10,
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.90),
            zorder=7
        )
        txt.set_path_effects([pe.withStroke(linewidth=3, foreground='white')])

        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('PC1', fontsize=12)
        ax.set_ylabel('PC2', fontsize=12)
        ax.set_xlim(main_xlim)
        ax.set_ylim(main_ylim)
        ax.grid(True, alpha=0.25)

        # inset：局部放大中间区域
        axins = inset_axes(ax, width="38%", height="38%", loc='upper left', borderpad=1.0)
        for i in range(traj.shape[1]):
            axins.plot(traj[:, i, 0], traj[:, i, 1], color='lightgray', alpha=0.25, linewidth=0.9)
        for i in np.where(keep_mask)[0]:
            axins.plot(traj[:, i, 0], traj[:, i, 1], color=color_main, alpha=0.75, linewidth=1.4)
            p = traj[mid_step, i]
            q = traj[mid_step + 1, i]
            d = (q - p) * 1.5
            axins.arrow(
                p[0], p[1], d[0], d[1],
                head_width=0.10, head_length=0.12,
                fc='black', ec='black',
                alpha=0.70, linewidth=0.7,
                length_includes_head=True
            )

        ell2 = Ellipse(
            xy=focus_center,
            width=ellipse_width,
            height=ellipse_height,
            angle=ellipse_angle,
            fill=False,
            linestyle='--',
            linewidth=1.5,
            edgecolor='darkorange',
            alpha=0.95
        )
        axins.add_patch(ell2)
        axins.set_xlim(focus_xlim)
        axins.set_ylim(focus_ylim)
        axins.set_xticks([])
        axins.set_yticks([])
        axins.set_title('middle region', fontsize=8)
        ax.indicate_inset_zoom(axins, edgecolor='darkorange', alpha=0.8)

    _draw_panel(axes[0], traj_off, stats_off, 'Potential OFF', '#9E9E9E')
    _draw_panel(axes[1], traj_on, stats_on, 'Potential ON', '#66BB6A')

    fig.suptitle(
        'Annotated ON/OFF trajectory comparison\n'
        'Middle-window coherence is computed only on the central trajectory cluster',
        fontsize=16,
        fontweight='bold'
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=220, bbox_inches='tight')
    plt.close(fig)

    # 可选：存 mat，方便你后面自己调图
    try:
        mat_path = save_path.replace('.png', '.mat')
        savemat(mat_path, {
            'traj_off': traj_off,
            'traj_on': traj_on,
            'selected_cell_mask': keep_mask.astype(np.int32),
            'selected_cell_indices': idx[keep_mask].astype(np.int32),
            'focus_center': focus_center,
            'focus_xlim': np.asarray(focus_xlim, dtype=np.float32),
            'focus_ylim': np.asarray(focus_ylim, dtype=np.float32),
            'main_xlim': np.asarray(main_xlim, dtype=np.float32),
            'main_ylim': np.asarray(main_ylim, dtype=np.float32),
            'coherence_off': np.array([stats_off['coherence']], dtype=np.float32),
            'coherence_on': np.array([stats_on['coherence']], dtype=np.float32),
            'middle_t0': np.array([t0], dtype=np.int32),
            'middle_t1': np.array([t1], dtype=np.int32),
        })
        print(f"  MAT saved: {mat_path}")
    except Exception as e:
        print(f"  MAT save skipped: {e}")

    print(f"Saved: {save_path}")
# =========================================================================
# Module 13: Transition / Guidance Gene Program Analysis
# =========================================================================
def _normalize_01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    xmin = float(np.nanmin(x))
    xmax = float(np.nanmax(x))
    if not np.isfinite(xmin) or not np.isfinite(xmax) or abs(xmax - xmin) < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - xmin) / (xmax - xmin + 1e-8)


def _is_placeholder_gene_name(gene_name: str) -> bool:
    gene = str(gene_name).strip().lower()
    if gene in {'', 'nan', 'none'}:
        return True
    placeholder_patterns = [
        r'^gene[_-]?\d+$', r'^feature[_-]?\d+$', r'^var[_-]?\d+$',
        r'^dim[_-]?\d+$', r'^latent[_-]?\d+$', r'^x\d+$', r'^g\d+$'
    ]
    return any(re.match(p, gene) for p in placeholder_patterns)


def _clean_gene_symbol(gene_name: str) -> str:
    raw = str(gene_name).strip()
    if not raw:
        return raw
    tokens = [raw]
    tokens.extend([tok for tok in re.split(r'[|,:;()\[\]{}\s]+', raw) if tok])
    def _score_token(tok: str):
        t = str(tok).strip()
        lower = t.lower()
        score = 0.0
        if not t:
            score -= 100.0
        if _is_placeholder_gene_name(lower):
            score -= 100.0
        if re.match(r'^ensdarg\d+$', lower):
            score -= 20.0
        if re.match(r'^[a-z][a-z0-9.-]{1,}$', lower):
            score += 5.0
        if any(lower.startswith(p) for p in ['wnt', 'fgf', 'hox', 'cdx', 'tbx', 'sox', 'pax', 'fox', 'gata', 'bmp', 'shh', 'her']):
            score += 3.0
        if not re.search(r'\d', lower):
            score += 0.5
        return score
    best = max(tokens, key=_score_token)
    best = str(best).strip()
    return best if best else raw


def _canonical_gene_family(gene_name: str, family_prefixes=None) -> str:
    raw = _clean_gene_symbol(gene_name)
    gene = raw.lower()
    if family_prefixes is None:
        family_prefixes = [
            'wnt', 'fgf', 'hox', 'cdx', 'tbx', 'sox', 'pax', 'fox',
            'dlx', 'msx', 'gata', 'hand', 'bmp', 'shh', 'notch', 'her', 'znf'
        ]

    candidate_tokens = [gene]
    candidate_tokens.extend([tok for tok in re.split(r'[|,:;()\[\]{}\s]+', gene) if tok])

    for tok in candidate_tokens:
        if _is_placeholder_gene_name(tok):
            continue
        if re.match(r'^ensdarg\d+', tok):
            continue
        for prefix in family_prefixes:
            if tok.startswith(prefix):
                return prefix.upper()
        m = re.match(r'[a-z]+', tok)
        if m:
            token = m.group(0)
            if token in {'si', 'zgc', 'ensdarg'}:
                continue
            return token[:5].upper() if len(token) > 5 else token.upper()
    return 'OTHER'


def _make_gene_names(gene_names, gene_dim: int):
    if gene_names is None:
        return np.array([f'gene_{i}' for i in range(gene_dim)], dtype=object)
    arr = np.asarray(gene_names, dtype=object).astype(str).reshape(-1)
    if arr.size == 0:
        return np.array([f'gene_{i}' for i in range(gene_dim)], dtype=object)
    if arr.size >= gene_dim:
        arr = arr[:gene_dim]
    else:
        pad = np.array([f'gene_{i}' for i in range(arr.size, gene_dim)], dtype=object)
        arr = np.concatenate([arr, pad], axis=0)
    cleaned = []
    for i, g in enumerate(arr):
        g = _clean_gene_symbol(g)
        cleaned.append(g if g else f'gene_{i}')
    return np.asarray(cleaned, dtype=object)


def _benjamini_hochberg(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    if p.size == 0:
        return p.astype(np.float32)
    order = np.argsort(p)
    ranked = p[order]
    n = float(len(ranked))
    adj = np.empty_like(ranked)
    prev = 1.0
    for i in range(len(ranked) - 1, -1, -1):
        rank = i + 1.0
        val = min(prev, ranked[i] * n / rank)
        adj[i] = val
        prev = val
    out = np.empty_like(adj)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out.astype(np.float32)


def _keyword_module_sets():
    return {
        'POSTERIOR_PATTERNING': ['cdx', 'hox', 'evx', 'sp5', 'msx', 'tbx', 'fgf', 'wnt', 'bmp', 'hand', 'msgn'],
        'MESODERM_SOMITE': ['tbx', 'tbxta', 'tbx16', 'msgn', 'meox', 'myod', 'myf', 'acta', 'col', 'fn1'],
        'HEMATOPOIESIS': ['spi1', 'runx', 'gata', 'tal1', 'lmo', 'ikzf', 'gfi1', 'mpx', 'lyz'],
        'NEURAL_SIGNALING': ['cntn', 'ntrk', 'grm', 'gria', 'gab', 'snap', 'stx', 'pde', 'scn', 'kcn', 'sv2', 'elav', 'neurod'],
        'AXON_GUIDANCE_ADHESION': ['cntn', 'ctnnd', 'kirrel', 'ncam', 'cadm', 'slit', 'robo', 'eph', 'sema', 'nrxn', 'ntrk', 'lrp1', 'tnx'],
        'TRANSPORT_CHANNEL': ['slc', 'atp', 'cacna', 'kcn', 'scn', 'clcn', 'trp'],
        'EPITHELIAL_CYTOSKELETON': ['krt', 'cldn', 'ocln', 'epcam', 'krtcap'],
        'ECM_MIGRATION': ['col', 'lama', 'lamb', 'lamc', 'itga', 'itgb', 'fn1', 'tnc', 'tnx', 'vcan'],
    }


def _gene_matches_patterns(gene_name: str, patterns) -> bool:
    g = _clean_gene_symbol(gene_name).lower()
    for pat in patterns:
        p = str(pat).lower().strip()
        if not p:
            continue
        if g.startswith(p):
            return True
    return False


def _run_enrichment_table(selected_genes, universe_genes, category_fn, min_hits=1):
    selected = [_clean_gene_symbol(g) for g in selected_genes if str(g).strip()]
    universe = [_clean_gene_symbol(g) for g in universe_genes if str(g).strip()]
    M = len(universe)
    N = len(selected)
    if M == 0 or N == 0:
        return pd.DataFrame(columns=['term', 'selected_hits', 'universe_hits', 'selected_size', 'universe_size', 'p_value', 'fdr', 'hit_genes'])

    sel_map = {}
    uni_map = {}
    for g in selected:
        for cat in set(category_fn(g)):
            sel_map.setdefault(cat, []).append(g)
    for g in universe:
        for cat in set(category_fn(g)):
            uni_map.setdefault(cat, []).append(g)

    rows = []
    for term, uni_hits in uni_map.items():
        if term in {'', 'OTHER', None}:
            continue
        K = len(uni_hits)
        x = len(sel_map.get(term, []))
        if x < min_hits:
            continue
        p_val = float(hypergeom.sf(x - 1, M, K, N))
        rows.append({
            'term': str(term),
            'selected_hits': int(x),
            'universe_hits': int(K),
            'selected_size': int(N),
            'universe_size': int(M),
            'p_value': p_val,
            'hit_genes': ', '.join(sorted(set(sel_map.get(term, []))))
        })
    if not rows:
        return pd.DataFrame(columns=['term', 'selected_hits', 'universe_hits', 'selected_size', 'universe_size', 'p_value', 'fdr', 'hit_genes'])
    out = pd.DataFrame(rows)
    out['fdr'] = _benjamini_hochberg(out['p_value'].to_numpy())
    out = out.sort_values(['fdr', 'p_value', 'selected_hits'], ascending=[True, True, False]).reset_index(drop=True)
    return out


def _run_family_enrichment(selected_genes, universe_genes, family_prefixes=None):
    return _run_enrichment_table(
        selected_genes,
        universe_genes,
        category_fn=lambda g: [_canonical_gene_family(g, family_prefixes=family_prefixes)],
        min_hits=1,
    )


def _run_keyword_module_enrichment(selected_genes, universe_genes):
    module_sets = _keyword_module_sets()
    def _cats(g):
        hits = [name for name, pats in module_sets.items() if _gene_matches_patterns(g, pats)]
        return hits if hits else ['OTHER']
    return _run_enrichment_table(selected_genes, universe_genes, category_fn=_cats, min_hits=1)


def _extract_enrichr_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower(): c for c in df.columns}
    term_col = cols.get('term', 'Term') if ('term' in cols or 'Term' in df.columns) else df.columns[0]
    p_col = None
    for key in ['adjusted p-value', 'adjusted_p_value', 'adj p-value', 'fdr']:
        if key in cols:
            p_col = cols[key]
            break
    raw_p_col = None
    for key in ['p-value', 'p_value', 'pvalue']:
        if key in cols:
            raw_p_col = cols[key]
            break
    combined_col = None
    for key in ['combined score', 'combined_score', 'combinedscore']:
        if key in cols:
            combined_col = cols[key]
            break
    genes_col = None
    for key in ['genes', 'overlapping genes', 'overlap genes']:
        if key in cols:
            genes_col = cols[key]
            break
    out = pd.DataFrame({
        'term': df[term_col].astype(str),
        'p_value': pd.to_numeric(df[raw_p_col], errors='coerce') if raw_p_col is not None else np.nan,
        'fdr': pd.to_numeric(df[p_col], errors='coerce') if p_col is not None else np.nan,
        'combined_score': pd.to_numeric(df[combined_col], errors='coerce') if combined_col is not None else np.nan,
        'hit_genes': df[genes_col].astype(str) if genes_col is not None else '',
    })
    return out


def _run_optional_enrichr(genes, save_dir, prefix, organism='Fish', gene_sets=None):
    genes = [g for g in [_clean_gene_symbol(x) for x in genes] if g and (not _is_placeholder_gene_name(g)) and (not re.match(r'^ensdarg\d+$', g.lower()))]
    genes = list(dict.fromkeys(genes))
    result = {
        'status': 'skipped',
        'reason': '',
        'csv': None,
        'df': pd.DataFrame(columns=['library', 'term', 'p_value', 'fdr', 'combined_score', 'hit_genes'])
    }
    if len(genes) < 3:
        result['reason'] = 'too_few_non_ensembl_genes'
        return result
    if gene_sets is None:
        gene_sets = ['GO_Biological_Process_2023', 'GO_Molecular_Function_2023', 'GO_Cellular_Component_2023']
    if isinstance(gene_sets, str):
        gene_sets = [x.strip() for x in gene_sets.split(',') if x.strip()]

    try:
        import gseapy as gp
    except Exception as e:
        result['reason'] = f'gseapy_not_available: {e}'
        return result

    frames = []
    errors = []
    for gs in gene_sets:
        try:
            enr = gp.enrichr(
                gene_list=genes,
                gene_sets=[gs],
                organism=organism,
                outdir=None,
                no_plot=True,
                cutoff=1.0,
            )
            res = getattr(enr, 'results', None)
            if res is None or len(res) == 0:
                continue
            tidy = _extract_enrichr_columns(pd.DataFrame(res))
            tidy['library'] = gs
            frames.append(tidy)
        except Exception as e:
            errors.append(f'{gs}: {e}')

    if not frames:
        result['reason'] = '; '.join(errors) if errors else 'no_results'
        return result

    df = pd.concat(frames, axis=0, ignore_index=True)
    if df['fdr'].isna().all() and (not df['p_value'].isna().all()):
        df['fdr'] = _benjamini_hochberg(df['p_value'].fillna(1.0).to_numpy())
    df = df.sort_values(['fdr', 'p_value', 'combined_score'], ascending=[True, True, False]).reset_index(drop=True)
    csv_path = os.path.join(save_dir, f'{prefix}_external_enrichment.csv')
    df.to_csv(csv_path, index=False)
    result.update({'status': 'ok', 'reason': '', 'csv': csv_path, 'df': df})
    return result



def _trajectory_gene_program_profile(
    trainer: FlowBoxTrainer,
    x_source: np.ndarray,
    cond_emb: np.ndarray,
    n_steps: int = 40,
):
    x = jnp.array(np.asarray(x_source, dtype=np.float32))
    cond = jnp.array(np.asarray(cond_emb, dtype=np.float32))

    if cond.ndim == 1:
        cond = cond[None, :]
    if cond.shape[0] != x.shape[0]:
        cond = jnp.broadcast_to(cond[:1], (x.shape[0], cond.shape[-1]))

    total_gene = []
    base_gene = []
    guidance_gene = []
    mean_velocity = []
    phi_mean = []
    guidance_ratio = []
    time_grid = []

    for step in range(n_steps):
        t_val = step / float(max(1, n_steps))
        t = jnp.full((x.shape[0],), t_val, dtype=jnp.float32)
        v, comp = trainer.model.apply(
            {'params': _get_model_params(trainer)},
            x, t, cond,
            training=False,
            return_components=True,
        )

        v_np = np.asarray(v, dtype=np.float32)
        base_np = np.asarray(comp.get('v_base_gene', v_np), dtype=np.float32)
        guide_np = np.asarray(comp.get('v_guidance_gene', np.zeros_like(v_np)), dtype=np.float32)
        phi_np = np.asarray(comp.get('phi', np.zeros(v_np.shape[0])), dtype=np.float32).reshape(-1)

        total_gene.append(np.mean(np.abs(v_np), axis=0))
        base_gene.append(np.mean(np.abs(base_np), axis=0))
        guidance_gene.append(np.mean(np.abs(guide_np), axis=0))
        mean_velocity.append(np.mean(v_np, axis=0))
        phi_mean.append(float(np.mean(phi_np)))

        total_norm = np.linalg.norm(v_np, axis=1)
        guide_norm = np.linalg.norm(guide_np, axis=1)
        guidance_ratio.append(float(np.mean(guide_norm / (total_norm + 1e-8))))
        time_grid.append(t_val)

        x = x + (1.0 / max(1, n_steps)) * v

    total_gene = np.asarray(total_gene, dtype=np.float32)
    base_gene = np.asarray(base_gene, dtype=np.float32)
    guidance_gene = np.asarray(guidance_gene, dtype=np.float32)
    mean_velocity = np.asarray(mean_velocity, dtype=np.float32)
    phi_mean = np.asarray(phi_mean, dtype=np.float32)
    guidance_ratio = np.asarray(guidance_ratio, dtype=np.float32)
    time_grid = np.asarray(time_grid, dtype=np.float32)

    curve = np.zeros(n_steps, dtype=np.float32)
    if n_steps > 1:
        dv = mean_velocity[1:] - mean_velocity[:-1]
        denom = np.linalg.norm(mean_velocity[:-1], axis=1) + 1e-8
        curve[1:] = np.linalg.norm(dv, axis=1) / denom

    phi_rate = np.zeros(n_steps, dtype=np.float32)
    if n_steps > 1:
        phi_rate[1:] = np.abs(np.diff(phi_mean))

    transition_signal = (
        _normalize_01(curve) +
        _normalize_01(guidance_ratio) +
        _normalize_01(phi_rate)
    ) / 3.0

    return {
        'time_grid': time_grid,
        'total_gene': total_gene,
        'base_gene': base_gene,
        'guidance_gene': guidance_gene,
        'phi_mean': phi_mean,
        'guidance_ratio': guidance_ratio,
        'curve': curve,
        'phi_rate': phi_rate,
        'transition_signal': transition_signal,
    }


def detect_transition_window(profile: dict, window_radius: int = 3) -> dict:
    signal = np.asarray(profile['transition_signal'], dtype=np.float32)
    center = int(np.argmax(signal)) if signal.size else 0
    start = max(0, center - int(window_radius))
    end = min(len(signal), center + int(window_radius) + 1)
    return {
        'center_idx': center,
        'start_idx': start,
        'end_idx': end,
        'center_t': float(profile['time_grid'][center]) if len(profile['time_grid']) else 0.0,
        'score': float(signal[center]) if signal.size else 0.0,
    }


def _sample_transition_subset(x_source, cond_emb, n_cells, seed=42):
    x_source = np.asarray(x_source, dtype=np.float32)
    cond_emb = np.asarray(cond_emb, dtype=np.float32)
    n_cells = min(int(n_cells), x_source.shape[0])
    if n_cells <= 0:
        raise ValueError('n_cells must be positive for transition gene analysis')

    rng = np.random.RandomState(int(seed))
    idx = np.arange(x_source.shape[0])
    if len(idx) > n_cells:
        idx = rng.choice(idx, size=n_cells, replace=False)
        idx.sort()

    x_eval = x_source[idx]
    cond_eval = cond_emb[idx] if cond_emb.ndim == 2 and cond_emb.shape[0] == x_source.shape[0] else cond_emb
    return x_eval, cond_eval, idx


def _compute_transition_gene_tables(
    profile_on: dict,
    profile_off: dict,
    gene_names,
    top_k: int = 30,
    window_radius: int = 3,
    family_prefixes=None,
    selected_gene_n: int = 24,
):
    transition = detect_transition_window(profile_on, window_radius=window_radius)
    s = transition['start_idx']
    e = transition['end_idx']

    on_total_score = np.asarray(profile_on['total_gene'][s:e].mean(axis=0), dtype=np.float32)
    on_base_score = np.asarray(profile_on['base_gene'][s:e].mean(axis=0), dtype=np.float32)
    on_guidance_score = np.asarray(profile_on['guidance_gene'][s:e].mean(axis=0), dtype=np.float32)
    off_total_score = np.asarray(profile_off['total_gene'][s:e].mean(axis=0), dtype=np.float32)

    delta_on_off = on_total_score - off_total_score
    delta_pos = np.maximum(delta_on_off, 0.0)
    on_vs_off_ratio = on_total_score / (off_total_score + 1e-8)
    guidance_specific_ratio = on_guidance_score / (on_total_score + 1e-8)
    guidance_specific_priority = (
        0.40 * _normalize_01(on_guidance_score) +
        0.30 * _normalize_01(delta_pos) +
        0.20 * _normalize_01(guidance_specific_ratio) +
        0.10 * _normalize_01(on_vs_off_ratio)
    )
    priority_score = (
        0.45 * _normalize_01(delta_pos) +
        0.35 * _normalize_01(on_guidance_score) +
        0.20 * _normalize_01(guidance_specific_ratio)
    )

    df = pd.DataFrame({
        'gene': gene_names,
        'clean_gene': [_clean_gene_symbol(g) for g in gene_names],
        'family': [_canonical_gene_family(g, family_prefixes=family_prefixes) for g in gene_names],
        'is_placeholder': [_is_placeholder_gene_name(g) for g in gene_names],
        'guidance_score': on_guidance_score,
        'on_base_score': on_base_score,
        'on_total_score': on_total_score,
        'off_total_score': off_total_score,
        'delta_on_off': delta_on_off,
        'delta_pos': delta_pos,
        'on_vs_off_ratio': on_vs_off_ratio,
        'guidance_specific_ratio': guidance_specific_ratio,
        'guidance_specific_priority': guidance_specific_priority,
        'priority_score': priority_score,
    }).sort_values(['guidance_specific_priority', 'priority_score', 'guidance_score'], ascending=False).reset_index(drop=True)

    rank_df = df[(~df['is_placeholder']) & (~df['clean_gene'].str.lower().str.match(r'^ensdarg\d+$'))].copy()
    if rank_df.empty:
        rank_df = df[~df['is_placeholder']].copy()
    if rank_df.empty:
        rank_df = df.copy()

    top_guidance = rank_df.sort_values(['priority_score', 'guidance_score'], ascending=False).head(top_k)['clean_gene'].tolist()
    top_guidance_specific = rank_df.sort_values(['guidance_specific_priority', 'guidance_score'], ascending=False).head(top_k)['clean_gene'].tolist()
    top_on_total = rank_df.sort_values('on_total_score', ascending=False).head(top_k)['clean_gene'].tolist()
    top_off_total = rank_df.sort_values('off_total_score', ascending=False).head(top_k)['clean_gene'].tolist()
    top_off_total_set = set(top_off_total)

    q_ratio = float(rank_df['guidance_specific_ratio'].quantile(0.60)) if len(rank_df) else 0.0
    q_guidance = float(rank_df['guidance_score'].quantile(0.50)) if len(rank_df) else 0.0
    q_delta = float(rank_df['delta_pos'].quantile(0.55)) if len(rank_df) else 0.0

    guidance_specific_df = rank_df[
        (rank_df['delta_on_off'] > 0) &
        (rank_df['guidance_specific_ratio'] >= q_ratio) &
        (rank_df['guidance_score'] >= q_guidance) &
        (rank_df['delta_pos'] >= q_delta)
    ].sort_values(['guidance_specific_priority', 'guidance_score'], ascending=False).copy()

    positive_df = rank_df[rank_df['delta_on_off'] > 0].sort_values(
        ['guidance_specific_priority', 'priority_score', 'guidance_score'], ascending=False
    ).copy()
    if positive_df.empty:
        positive_df = rank_df.sort_values(
            ['guidance_specific_priority', 'priority_score', 'guidance_score'], ascending=False
        ).copy()

    selected_gene_n = max(int(selected_gene_n), min(int(top_k), max(1, len(positive_df))))
    if len(guidance_specific_df) < selected_gene_n:
        selected_for_enrichment = positive_df.head(min(selected_gene_n, len(positive_df)))['clean_gene'].tolist()
    else:
        selected_for_enrichment = guidance_specific_df.head(min(selected_gene_n, len(guidance_specific_df)))['clean_gene'].tolist()
    if len(selected_for_enrichment) < min(selected_gene_n, len(rank_df)):
        fallback = rank_df.sort_values(
            ['guidance_specific_priority', 'priority_score', 'guidance_score'], ascending=False
        ).head(min(selected_gene_n, len(rank_df)))['clean_gene'].tolist()
        selected_for_enrichment = list(dict.fromkeys(selected_for_enrichment + fallback))[:min(selected_gene_n, len(rank_df))]

    # Expand the guidance-specific ranking output to the selected set size for stronger enrichment power.
    guidance_specific_df = positive_df.head(min(max(selected_gene_n, top_k), len(positive_df))).copy()
    if guidance_specific_df.empty:
        guidance_specific_df = rank_df.sort_values(
            ['guidance_specific_priority', 'priority_score', 'guidance_score'], ascending=False
        ).head(min(max(selected_gene_n, top_k), len(rank_df))).copy()

    guidance_specific = guidance_specific_df.head(top_k)['clean_gene'].tolist()
    guidance_enhanced = rank_df[
        (rank_df['delta_on_off'] > 0) &
        (rank_df['guidance_score'] >= q_guidance) &
        (rank_df['clean_gene'].isin(top_off_total_set))
    ].sort_values(['priority_score', 'guidance_score'], ascending=False).head(top_k)['clean_gene'].tolist()

    shared_main = rank_df[
        rank_df['clean_gene'].isin(set(top_on_total).intersection(top_off_total_set))
    ].sort_values('on_total_score', ascending=False).head(top_k)['clean_gene'].tolist()

    category_map = {}
    for g in shared_main:
        category_map[g] = 'shared_main_effect'
    for g in guidance_enhanced:
        category_map[g] = 'guidance_enhanced'
    for g in guidance_specific:
        category_map[g] = 'guidance_specific'
    df['category'] = df['clean_gene'].map(category_map).fillna('other')

    family_counts = (
        df[(df['clean_gene'].isin(selected_for_enrichment)) & (df['family'] != 'OTHER')]
        .groupby('family')['clean_gene']
        .count()
        .sort_values(ascending=False)
    )

    universe_genes = rank_df['clean_gene'].tolist()
    family_enrich_df = _run_family_enrichment(selected_for_enrichment, universe_genes, family_prefixes=family_prefixes)
    keyword_enrich_df = _run_keyword_module_enrichment(selected_for_enrichment, universe_genes)

    return {
        'transition': transition,
        'window_start_idx': int(s),
        'window_end_idx': int(e),
        'df': df,
        'rank_df': rank_df,
        'guidance_specific_df': guidance_specific_df,
        'family_counts': family_counts,
        'selected_for_enrichment': selected_for_enrichment,
        'universe_genes': universe_genes,
        'family_enrich_df': family_enrich_df,
        'keyword_enrich_df': keyword_enrich_df,
        'top_guidance': top_guidance,
        'top_guidance_specific': top_guidance_specific,
        'guidance_specific': guidance_specific,
        'guidance_enhanced': guidance_enhanced,
        'shared_main': shared_main,
        'top_on_total': top_on_total,
        'top_off_total': top_off_total,
        'on_total_score': on_total_score,
        'on_base_score': on_base_score,
        'on_guidance_score': on_guidance_score,
        'off_total_score': off_total_score,
        'guidance_specific_ratio': guidance_specific_ratio,
        'guidance_specific_priority': guidance_specific_priority,
        'priority_score': priority_score,
        'delta_on_off': delta_on_off,
        'selected_gene_n': int(min(selected_gene_n, len(rank_df))),
    }


def _make_guidance_timecourse_df(profile_on, profile_off, selected_genes, gene_names, transition):
    clean_names = [_clean_gene_symbol(g) for g in gene_names]
    gene_to_idx = {}
    for i, g in enumerate(clean_names):
        gene_to_idx.setdefault(g, i)

    rows = []
    for gene in selected_genes:
        if gene not in gene_to_idx:
            continue
        gi = gene_to_idx[gene]
        for step, t_val in enumerate(profile_on['time_grid']):
            rows.append({
                'gene': gene,
                'time_t': float(t_val),
                'on_total': float(profile_on['total_gene'][step, gi]),
                'off_total': float(profile_off['total_gene'][step, gi]),
                'on_base': float(profile_on['base_gene'][step, gi]),
                'on_guidance_extra': float(profile_on['guidance_gene'][step, gi]),
                'transition_center_t': float(transition['center_t']),
                'in_transition_window': int(transition['start_idx'] <= step < transition['end_idx']),
            })
    return pd.DataFrame(rows)


def _plot_guidance_timecourse(timecourse_df, transition, save_path, top_n=9):
    if timecourse_df is None or len(timecourse_df) == 0:
        return None
    genes = list(dict.fromkeys(timecourse_df['gene'].astype(str).tolist()))[:max(1, int(top_n))]
    n_genes = len(genes)
    ncols = 3
    nrows = int(np.ceil(n_genes / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.8 * nrows), squeeze=False)
    axes = axes.reshape(-1)
    for ax, gene in zip(axes, genes):
        sub = timecourse_df[timecourse_df['gene'] == gene].sort_values('time_t')
        ax.plot(sub['time_t'], sub['on_total'], linewidth=2.0, label='ON total')
        ax.plot(sub['time_t'], sub['off_total'], linewidth=2.0, label='OFF total')
        ax.plot(sub['time_t'], sub['on_guidance_extra'], linewidth=1.8, linestyle='--', label='ON guidance extra')
        ax.axvspan(float(sub['time_t'].iloc[max(0, transition['start_idx'])]), float(sub['time_t'].iloc[min(len(sub)-1, transition['end_idx']-1)]), color='orange', alpha=0.18)
        ax.axvline(transition['center_t'], color='red', linestyle='--', linewidth=1.2)
        ax.set_title(str(gene), fontsize=10, fontweight='bold')
        ax.set_xlabel('Trajectory time t')
        ax.set_ylabel('Gene score')
        ax.grid(True, alpha=0.25)
    for ax in axes[n_genes:]:
        ax.set_axis_off()
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='upper center', ncol=3, fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return save_path


def _run_guidance_repeat_stability(
    trainer_enabled: FlowBoxTrainer,
    trainer_disabled: FlowBoxTrainer,
    x_source: np.ndarray,
    cond_emb: np.ndarray,
    gene_names,
    top_k: int = 30,
    window_radius: int = 3,
    family_prefixes=None,
    selected_gene_n: int = 24,
    n_repeats: int = 5,
    repeat_n_cells: int = None,
):
    if n_repeats is None or int(n_repeats) <= 1:
        return {
            'repeat_records': pd.DataFrame(columns=['repeat_id', 'seed', 'gene', 'rank', 'transition_center_t']),
            'stability_df': pd.DataFrame(columns=['gene', 'count', 'frequency', 'mean_rank']),
            'summary': {'n_repeats': int(max(1, n_repeats or 1)), 'mean_jaccard': np.nan, 'median_jaccard': np.nan, 'mean_transition_center_t': np.nan},
        }

    repeat_n_cells = int(repeat_n_cells) if repeat_n_cells is not None and int(repeat_n_cells) > 0 else int(min(len(x_source), max(16, selected_gene_n * 2)))
    base_seeds = [101, 211, 307, 401, 503, 601, 709, 809, 907, 1009]
    seeds = base_seeds[:int(n_repeats)]
    if len(seeds) < int(n_repeats):
        seeds.extend(list(range(1201, 1201 + int(n_repeats) - len(seeds))))

    repeat_rows = []
    gene_rows = []
    gene_sets = []
    centers = []
    for repeat_id, seed in enumerate(seeds):
        x_eval, cond_eval, _ = _sample_transition_subset(x_source, cond_emb, repeat_n_cells, seed=seed)
        profile_on = _trajectory_gene_program_profile(trainer_enabled, x_eval, cond_eval, n_steps=max(10, int(40)))
        profile_off = _trajectory_gene_program_profile(trainer_disabled, x_eval, cond_eval, n_steps=max(10, int(40)))
        tables = _compute_transition_gene_tables(
            profile_on, profile_off, gene_names=gene_names, top_k=top_k,
            window_radius=window_radius, family_prefixes=family_prefixes,
            selected_gene_n=selected_gene_n,
        )
        selected = list(tables['selected_for_enrichment'])
        gene_sets.append(set(selected))
        centers.append(float(tables['transition']['center_t']))
        repeat_rows.append({
            'repeat_id': int(repeat_id),
            'seed': int(seed),
            'n_cells': int(repeat_n_cells),
            'transition_center_t': float(tables['transition']['center_t']),
            'selected_size': int(len(selected)),
        })
        for rank, gene in enumerate(selected, start=1):
            gene_rows.append({
                'repeat_id': int(repeat_id),
                'seed': int(seed),
                'gene': str(gene),
                'rank': int(rank),
                'transition_center_t': float(tables['transition']['center_t']),
            })

    repeat_df = pd.DataFrame(repeat_rows)
    gene_df = pd.DataFrame(gene_rows)
    if gene_df.empty:
        stability_df = pd.DataFrame(columns=['gene', 'count', 'frequency', 'mean_rank'])
    else:
        stability_df = gene_df.groupby('gene').agg(
            count=('gene', 'size'),
            frequency=('gene', lambda s: float(len(s)) / max(1, int(n_repeats))),
            mean_rank=('rank', 'mean'),
        ).reset_index().sort_values(['count', 'mean_rank', 'gene'], ascending=[False, True, True]).reset_index(drop=True)

    jaccards = []
    for a, b in itertools.combinations(gene_sets, 2):
        if not a and not b:
            jaccards.append(1.0)
        else:
            jaccards.append(float(len(a.intersection(b)) / max(1, len(a.union(b)))))

    summary = {
        'n_repeats': int(n_repeats),
        'repeat_n_cells': int(repeat_n_cells),
        'mean_jaccard': float(np.mean(jaccards)) if jaccards else np.nan,
        'median_jaccard': float(np.median(jaccards)) if jaccards else np.nan,
        'mean_transition_center_t': float(np.mean(centers)) if centers else np.nan,
        'std_transition_center_t': float(np.std(centers)) if centers else np.nan,
    }
    return {'repeat_records': repeat_df, 'gene_repeat_df': gene_df, 'stability_df': stability_df, 'summary': summary}


def _plot_guidance_repeat_stability(stability_df, save_path, top_n=20):
    if stability_df is None or len(stability_df) == 0:
        return None
    show_df = stability_df.head(int(max(5, top_n))).copy().iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(show_df) + 1.5)))
    ax.barh(show_df['gene'], show_df['frequency'], color='#7E57C2', alpha=0.88)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel('Selection frequency across repeats')
    ax.set_title('Repeat stability of guidance-specific genes', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.25, axis='x')
    for y, (_, row) in enumerate(show_df.iterrows()):
        ax.text(min(1.02, row['frequency'] + 0.02), y, f"mean rank={row['mean_rank']:.1f}", va='center', fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return save_path


def analyze_transition_gene_program(
    trainer_enabled: FlowBoxTrainer,
    trainer_disabled: FlowBoxTrainer,
    x_source: np.ndarray,
    cond_emb: np.ndarray,
    gene_names=None,
    condition_name: str = 'heldout_condition',
    save_dir: str = './transition_gene_program',
    n_cells: int = 64,
    n_steps: int = 40,
    top_k: int = 30,
    window_radius: int = 3,
    family_prefixes=None,
    enrich_top_n: int = 24,
    enrich_organism: str = 'fish',
    enrich_gene_sets=None,
    timecourse_top_n: int = 9,
    n_repeat_subsets: int = 5,
    repeat_n_cells: int = None,
    run_external_enrichment: bool = False,
    run_repeat_stability: bool = False,
):
    os.makedirs(save_dir, exist_ok=True)

    x_source = np.asarray(x_source, dtype=np.float32)
    cond_emb = np.asarray(cond_emb, dtype=np.float32)
    x_eval, cond_eval, idx = _sample_transition_subset(x_source, cond_emb, n_cells, seed=42)
    gene_names = _make_gene_names(gene_names, x_eval.shape[1])

    profile_on = _trajectory_gene_program_profile(trainer_enabled, x_eval, cond_eval, n_steps=n_steps)
    profile_off = _trajectory_gene_program_profile(trainer_disabled, x_eval, cond_eval, n_steps=n_steps)
    tables = _compute_transition_gene_tables(
        profile_on, profile_off, gene_names=gene_names, top_k=top_k,
        window_radius=window_radius, family_prefixes=family_prefixes,
        selected_gene_n=max(int(enrich_top_n), min(int(top_k), 20)),
    )

    transition = tables['transition']
    s = tables['window_start_idx']
    e = tables['window_end_idx']
    df = tables['df']
    rank_df = tables['rank_df']
    guidance_specific_df = tables['guidance_specific_df']
    family_counts = tables['family_counts']
    selected_for_enrichment = tables['selected_for_enrichment']
    universe_genes = tables['universe_genes']
    family_enrich_df = tables['family_enrich_df']
    keyword_enrich_df = tables['keyword_enrich_df']
    top_guidance = tables['top_guidance']
    top_guidance_specific = tables['top_guidance_specific']
    guidance_specific = tables['guidance_specific']
    guidance_enhanced = tables['guidance_enhanced']
    shared_main = tables['shared_main']
    on_total_score = tables['on_total_score']
    on_base_score = tables['on_base_score']
    on_guidance_score = tables['on_guidance_score']
    off_total_score = tables['off_total_score']
    guidance_specific_ratio = tables['guidance_specific_ratio']
    guidance_specific_priority = tables['guidance_specific_priority']
    priority_score = tables['priority_score']
    delta_on_off = tables['delta_on_off']

    if run_external_enrichment:
        external_enrich = _run_optional_enrichr(
            selected_for_enrichment,
            save_dir=save_dir,
            prefix=f'{condition_name}_guidance_specific',
            organism=enrich_organism,
            gene_sets=enrich_gene_sets,
        )
    else:
        external_enrich = {
            'status': 'skipped',
            'reason': 'disabled_by_pipeline',
            'csv': None,
            'df': pd.DataFrame(columns=['library', 'term', 'p_value', 'fdr', 'combined_score', 'hit_genes'])
        }

    csv_path = os.path.join(save_dir, f'{condition_name}_transition_gene_scores.csv')
    df.to_csv(csv_path, index=False)
    guidance_csv_path = os.path.join(save_dir, f'{condition_name}_guidance_specific_ranking.csv')
    guidance_specific_df.to_csv(guidance_csv_path, index=False)
    selected_txt_path = os.path.join(save_dir, f'{condition_name}_guidance_specific_genes.txt')
    with open(selected_txt_path, 'w', encoding='utf-8') as f:
        for g in selected_for_enrichment:
            f.write(str(g).strip() + '\n')

    family_enrich_csv = os.path.join(save_dir, f'{condition_name}_family_enrichment.csv')
    family_enrich_df.to_csv(family_enrich_csv, index=False)
    keyword_enrich_csv = os.path.join(save_dir, f'{condition_name}_keyword_module_enrichment.csv')
    keyword_enrich_df.to_csv(keyword_enrich_csv, index=False)

    # Time-series ON/OFF contrast for the selected guidance-specific genes.
    timecourse_genes = selected_for_enrichment[:min(len(selected_for_enrichment), max(1, int(timecourse_top_n)))]
    timecourse_df = _make_guidance_timecourse_df(profile_on, profile_off, timecourse_genes, gene_names, transition)
    timecourse_csv = os.path.join(save_dir, f'{condition_name}_gene_timecourse.csv')
    timecourse_df.to_csv(timecourse_csv, index=False)
    timecourse_png = os.path.join(save_dir, f'{condition_name}_gene_timecourse.png')
    _plot_guidance_timecourse(timecourse_df, transition, save_path=timecourse_png, top_n=timecourse_top_n)

    # Lightweight repeat stability analysis across seeds / subsets, without retraining.
    if run_repeat_stability:
        repeat_pack = _run_guidance_repeat_stability(
            trainer_enabled=trainer_enabled,
            trainer_disabled=trainer_disabled,
            x_source=x_source,
            cond_emb=cond_emb,
            gene_names=gene_names,
            top_k=top_k,
            window_radius=window_radius,
            family_prefixes=family_prefixes,
            selected_gene_n=max(int(enrich_top_n), min(int(top_k), 20)),
            n_repeats=n_repeat_subsets,
            repeat_n_cells=repeat_n_cells if repeat_n_cells is not None else max(24, int(0.75 * len(idx))),
        )
        repeat_records_csv = os.path.join(save_dir, f'{condition_name}_repeat_records.csv')
        repeat_gene_csv = os.path.join(save_dir, f'{condition_name}_repeat_gene_ranks.csv')
        stability_csv = os.path.join(save_dir, f'{condition_name}_repeat_stability.csv')
        repeat_pack['repeat_records'].to_csv(repeat_records_csv, index=False)
        repeat_pack['gene_repeat_df'].to_csv(repeat_gene_csv, index=False)
        repeat_pack['stability_df'].to_csv(stability_csv, index=False)
        stability_png = os.path.join(save_dir, f'{condition_name}_repeat_stability.png')
        _plot_guidance_repeat_stability(repeat_pack['stability_df'], stability_png, top_n=max(12, min(20, len(repeat_pack['stability_df']))))
    else:
        repeat_pack = {
            'repeat_records': pd.DataFrame(columns=['repeat_id', 'seed', 'n_cells', 'transition_center_t', 'selected_size']),
            'gene_repeat_df': pd.DataFrame(columns=['repeat_id', 'seed', 'gene', 'rank', 'transition_center_t']),
            'stability_df': pd.DataFrame(columns=['gene', 'count', 'frequency', 'mean_rank']),
            'summary': {'n_repeats': 0, 'mean_jaccard': np.nan, 'median_jaccard': np.nan, 'mean_transition_center_t': np.nan},
        }
        repeat_records_csv = None
        repeat_gene_csv = None
        stability_csv = None
        stability_png = None

    top_table = df[df['clean_gene'].isin(top_guidance_specific)].copy()
    if top_table.empty:
        top_table = guidance_specific_df.head(top_k).copy()
    top_table = top_table.sort_values(['guidance_specific_priority', 'guidance_score'], ascending=False)

    fig, axes = plt.subplots(4, 1, figsize=(14, 21))

    t = profile_on['time_grid']
    axes[0].plot(t, profile_on['curve'], label='Curve', linewidth=2)
    axes[0].plot(t, profile_on['guidance_ratio'], label='Guidance ratio', linewidth=2)
    axes[0].plot(t, profile_on['phi_rate'], label='|dPhi/dt|', linewidth=2)
    axes[0].plot(t, profile_on['transition_signal'], label='Transition signal', linewidth=2.5, color='black')
    axes[0].axvspan(t[s], t[e - 1], color='orange', alpha=0.2, label='Transition window')
    axes[0].axvline(transition['center_t'], color='red', linestyle='--', linewidth=1.5)
    axes[0].set_title(f'Transition detection | {condition_name}', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Trajectory time t')
    axes[0].set_ylabel('Score')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    show_df = top_table.head(min(15, len(top_table))).iloc[::-1]
    colors = [
        '#4CAF50' if c == 'guidance_specific' else '#FF9800' if c == 'guidance_enhanced' else '#90CAF9'
        for c in show_df['category']
    ]
    axes[1].barh(show_df['clean_gene'], show_df['on_total_score'], color='#90CAF9', alpha=0.55, label='ON total score')
    axes[1].barh(show_df['clean_gene'], show_df['guidance_score'], color=colors, alpha=0.92, label='ON guidance extra')
    axes[1].plot(show_df['off_total_score'], show_df['clean_gene'], 'ko', markersize=4, label='OFF total score')
    axes[1].set_title('Guidance-specific transition genes | ON total vs OFF total', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Transition-window score')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3, axis='x')

    if len(family_counts) > 0:
        fam_show = family_counts.head(12).iloc[::-1]
        axes[2].barh(fam_show.index.astype(str), fam_show.values, color='#7E57C2', alpha=0.85)
        axes[2].set_title('Family concentration among guidance-specific genes', fontsize=13, fontweight='bold')
        axes[2].set_xlabel('Gene count')
        axes[2].grid(True, alpha=0.3, axis='x')
    else:
        axes[2].text(0.5, 0.5, 'No strong family concentration\n(this can still be biologically meaningful if pathway/module enrichment is coherent)', transform=axes[2].transAxes,
                     ha='center', va='center', fontsize=12)
        axes[2].set_axis_off()

    ext_df = external_enrich.get('df', pd.DataFrame())
    if isinstance(ext_df, pd.DataFrame) and len(ext_df) > 0:
        term_df = ext_df.head(10).copy().iloc[::-1]
        term_df['score'] = -np.log10(term_df['fdr'].fillna(term_df['p_value']).clip(lower=1e-12))
        labels = [f"{lib}: {term}" if len(str(term)) < 42 else f"{lib}: {str(term)[:39]}..." for lib, term in zip(term_df['library'], term_df['term'])]
        axes[3].barh(labels, term_df['score'], color='#26A69A', alpha=0.88)
        axes[3].set_title('External GO/pathway enrichment of guidance-specific genes', fontsize=13, fontweight='bold')
        axes[3].set_xlabel('-log10(FDR)')
        axes[3].grid(True, alpha=0.3, axis='x')
    elif len(keyword_enrich_df) > 0:
        key_show = keyword_enrich_df.head(10).copy().iloc[::-1]
        key_show['score'] = -np.log10(key_show['fdr'].clip(lower=1e-12))
        axes[3].barh(key_show['term'], key_show['score'], color='#26A69A', alpha=0.88)
        axes[3].set_title('Offline keyword-module enrichment of guidance-specific genes', fontsize=13, fontweight='bold')
        axes[3].set_xlabel('-log10(FDR)')
        axes[3].grid(True, alpha=0.3, axis='x')
    else:
        reason = external_enrich.get('reason', 'no_enrichment_result')
        axes[3].text(0.5, 0.58, 'No GO/pathway enrichment result available', transform=axes[3].transAxes,
                     ha='center', va='center', fontsize=12)
        axes[3].text(0.5, 0.42, f'External status: {reason}', transform=axes[3].transAxes,
                     ha='center', va='center', fontsize=10)
        axes[3].set_axis_off()

    plt.tight_layout()
    fig_path = os.path.join(save_dir, f'{condition_name}_transition_gene_program.png')
    plt.savefig(fig_path, dpi=200, bbox_inches='tight')
    plt.close()

    mat_path = os.path.join(save_dir, f'{condition_name}_transition_gene_program.mat')
    savemat(mat_path, {
        'time_grid': profile_on['time_grid'],
        'curve': profile_on['curve'],
        'guidance_ratio': profile_on['guidance_ratio'],
        'phi_rate': profile_on['phi_rate'],
        'transition_signal': profile_on['transition_signal'],
        'on_total_score': on_total_score,
        'off_total_score': off_total_score,
        'on_guidance_score': on_guidance_score,
        'on_base_score': on_base_score,
        'guidance_specific_ratio': guidance_specific_ratio,
        'guidance_specific_priority': guidance_specific_priority,
        'priority_score': priority_score,
        'delta_on_off': delta_on_off,
        'transition_start_idx': int(s),
        'transition_end_idx': int(e),
        'transition_center_idx': int(transition['center_idx']),
    })

    stable_genes = repeat_pack['stability_df'].head(10)['gene'].astype(str).tolist() if len(repeat_pack['stability_df']) else []
    summary = {
        'condition_name': condition_name,
        'n_cells': int(len(idx)),
        'n_steps': int(n_steps),
        'top_k': int(top_k),
        'enrich_top_n': int(len(selected_for_enrichment)),
        'timecourse_top_n': int(min(len(timecourse_genes), max(1, int(timecourse_top_n)))),
        'n_repeat_subsets': int(n_repeat_subsets),
        'placeholder_gene_fraction': float(df['is_placeholder'].mean()),
        'transition': transition,
        'top_guidance_genes': top_guidance,
        'top_guidance_specific_genes': top_guidance_specific,
        'guidance_specific_genes': guidance_specific,
        'selected_for_enrichment': selected_for_enrichment,
        'guidance_enhanced_genes': guidance_enhanced,
        'shared_main_effect_genes': shared_main,
        'top_guidance_families': {k: int(v) for k, v in family_counts.head(12).to_dict().items()},
        'family_enrichment_top_terms': family_enrich_df.head(10).to_dict(orient='records'),
        'keyword_module_enrichment_top_terms': keyword_enrich_df.head(10).to_dict(orient='records'),
        'external_enrichment_status': {
            'status': external_enrich.get('status', 'unknown'),
            'reason': external_enrich.get('reason', ''),
            'top_terms': ext_df.head(10).to_dict(orient='records') if isinstance(ext_df, pd.DataFrame) else [],
        },
        'repeat_stability': {
            **repeat_pack['summary'],
            'top_stable_genes': stable_genes,
        },
        'artifacts': {
            'csv': csv_path,
            'guidance_specific_csv': guidance_csv_path,
            'guidance_specific_txt': selected_txt_path,
            'family_enrichment_csv': family_enrich_csv,
            'keyword_module_enrichment_csv': keyword_enrich_csv,
            'external_enrichment_csv': external_enrich.get('csv', None),
            'gene_timecourse_csv': timecourse_csv,
            'gene_timecourse_png': timecourse_png,
            'repeat_records_csv': repeat_records_csv,
            'repeat_gene_ranks_csv': repeat_gene_csv,
            'repeat_stability_csv': stability_csv,
            'repeat_stability_png': stability_png,
            'png': fig_path,
            'mat': mat_path,
        },
    }

    json_path = os.path.join(save_dir, f'{condition_name}_transition_gene_program_summary.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    summary['artifacts']['json'] = json_path

    print(f"Saved: {fig_path}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {guidance_csv_path}")
    print(f"Saved: {timecourse_png}")
    print(f"Saved: {stability_png}")
    print(f"Saved: {json_path}")
    return summary


# =========================================================================
# Module 13: GuidedCellFlow 接口
# =========================================================================
if CELLFLOW_AVAILABLE:
    class GuidedCellFlow(CellFlow):
        def __init__(self, adata: ad.AnnData, solver: str = "otfm"):
            super().__init__(adata, solver)
            self._gamma = 0.1
            self._flowbox_trainer = None
            self._flowbox_model = None
            self._enable_dissipation = True

        def prepare_model(
            self,
            latent_dim: int = 256,
            hidden_dims: Sequence[int] = (512, 512),
            time_embed_dim: int = 256,
            gamma: float = 0.1,
            dissipation_lambda: float = 0.5,  # 兼容旧接口，不再使用
            ranking_margin: float = 1.0,
            use_latent_bottleneck: bool = False,
            enable_dissipation: bool = True,
            warmup_steps: int = 1000,
            ema_decay: float = 0.99,
            **kwargs
        ):
            print("=" * 70)
            print("INITIALIZING GuidedCellFlow (FlowBox)")
            print(f"Potential: {'ON (adaptive weighting)' if enable_dissipation else 'OFF'}")
            print(f"ranking_margin={ranking_margin}, warmup={warmup_steps}, ema_decay={ema_decay}")
            print("=" * 70)

            self._gamma = gamma
            self._enable_dissipation = enable_dissipation

            gene_dim = self._data_dim if hasattr(self, '_data_dim') else 2000

            self._flowbox_model = FlowBoxModel(
                gene_dim=gene_dim,
                latent_dim=latent_dim,
                condition_dim=kwargs.get('condition_embedding_dim', 256),
                hidden_dims=tuple(hidden_dims),
                time_embed_dim=time_embed_dim,
                gamma=gamma,
                enable_dissipation=enable_dissipation,
                use_latent_bottleneck=use_latent_bottleneck,
                dropout_rate=kwargs.get('dropout_rate', 0.1),
            )

            self._flowbox_trainer = FlowBoxTrainer(
                model=self._flowbox_model,
                learning_rate=kwargs.get('learning_rate', 2e-4),
                weight_decay=kwargs.get('weight_decay', 1e-4),
                ranking_margin=ranking_margin,
                gamma=gamma,
                warmup_steps=warmup_steps,
                ema_decay=ema_decay,
            )

            parent_keys = [
                'condition_mode', 'regularization', 'pooling', 'pooling_kwargs',
                'layers_before_pool', 'layers_after_pool', 'condition_embedding_dim',
                'cond_output_dropout', 'condition_encoder_kwargs',
                'pool_sample_covariates', 'time_freqs', 'time_max_period',
                'time_encoder_dims', 'time_encoder_dropout',
                'hidden_dims', 'hidden_dropout', 'conditioning',
                'conditioning_kwargs', 'decoder_dims', 'decoder_dropout',
                'vf_act_fn', 'vf_kwargs', 'probability_path', 'match_fn',
                'optimizer', 'solver_kwargs',
                'layer_norm_before_concatenation',
                'linear_projection_before_concatenation', 'seed'
            ]
            safe_kwargs = {k: v for k, v in kwargs.items() if k in parent_keys}

            try:
                super().prepare_model(**safe_kwargs)
            except Exception as e:
                print(f"Warning: {e}")

            print("FlowBox ready")

        def train_flowbox(
            self,
            data_ctrl: np.ndarray,
            data_pert: np.ndarray,
            cond_embeddings: np.ndarray = None,
            num_iterations: int = 1000,
            batch_size: int = 256,
            save_dir: str = './flowbox_results',
        ):
            if cond_embeddings is None:
                cond_embeddings = np.zeros((1, self._flowbox_model.condition_dim))

            return self._flowbox_trainer.train(
                data_ctrl, data_pert, cond_embeddings,
                num_iterations=num_iterations,
                batch_size=batch_size,
                save_dir=save_dir,
            )

        def run_ablation(
            self,
            data_ctrl: np.ndarray,
            data_pert: np.ndarray,
            cond_embeddings: np.ndarray = None,
            n_repeats: int = 5,
            num_iterations: int = 500,
            save_dir: str = './ablation_results',
        ):
            if cond_embeddings is None:
                cond_embeddings = np.zeros((1, self._flowbox_model.condition_dim))

            gene_dim = data_ctrl.shape[1]

            ablation = AblationExperiment(
                data_ctrl, data_pert, cond_embeddings,
                gene_dim=gene_dim,
                condition_dim=self._flowbox_model.condition_dim,
                n_repeats=n_repeats,
            )
            ablation.run(
                num_iterations=num_iterations,
                save_dir=save_dir,
            )
            return ablation

        def verify_gradient_flow(self, data_ctrl, data_pert, cond_emb=None):
            batch_size = min(32, data_ctrl.shape[0])

            if cond_emb is None:
                cond_emb = np.zeros((batch_size, self._flowbox_model.condition_dim))

            sample_batch = {
                'x_ctrl': jnp.array(data_ctrl[:batch_size]),
                'x_pert': jnp.array(data_pert[:batch_size]),
                't': jnp.ones(batch_size) * 0.5,
                'cond_emb': jnp.array(
                    cond_emb[:batch_size] if cond_emb.shape[0] >= batch_size
                    else np.broadcast_to(cond_emb[:1], (batch_size, cond_emb.shape[-1]))
                ),
            }

            return check_gradient_flow(self._flowbox_trainer, sample_batch)

        def generate_all_visualizations(
            self,
            data_ctrl: np.ndarray,
            data_pert: np.ndarray,
            trainer_disabled: FlowBoxTrainer = None,
            ablation: AblationExperiment = None,
            gradient_report: dict = None,
            save_dir: str = './flowbox_viz',
        ):
            os.makedirs(save_dir, exist_ok=True)
            trainer = self._flowbox_trainer

            print("\n" + "=" * 70)
            print("Generating FlowBox Visualizations")
            print("=" * 70)

            try:
                plot_field_potential_2d(
                    trainer, trainer_disabled,
                    data_ctrl, data_pert,
                    save_path=os.path.join(save_dir, 'viz_01.png')
                )
            except Exception as e:
                print(f"Viz 1 failed: {e}")

            try:
                plot_3d_potential_landscape(
                    trainer, data_ctrl, data_pert,
                    save_path=os.path.join(save_dir, 'viz_02.png')
                )
            except Exception as e:
                print(f"Viz 2 failed: {e}")

            try:
                plot_trajectory_decomposition(
                    trainer, data_ctrl,
                    save_path=os.path.join(save_dir, 'viz_06.png')
                )
            except Exception as e:
                print(f"Viz 6 failed: {e}")

            print("\nFocused core visualizations done!")

else:
    class GuidedCellFlow:
        def __init__(self, gene_dim, condition_dim=256):
            self.gene_dim = gene_dim
            self.condition_dim = condition_dim
            self._flowbox_model = None
            self._flowbox_trainer = None

        def prepare_model(self, **kwargs):
            model_kwargs = {k: v for k, v in kwargs.items() if k in FlowBoxModel.__dataclass_fields__}
            self._flowbox_model = FlowBoxModel(
                gene_dim=self.gene_dim,
                condition_dim=self.condition_dim,
                **model_kwargs
            )

            trainer_keys = ['learning_rate', 'weight_decay', 'ranking_margin', 'gamma', 'warmup_steps', 'ema_decay']
            trainer_kwargs = {k: v for k, v in kwargs.items() if k in trainer_keys}
            self._flowbox_trainer = FlowBoxTrainer(
                model=self._flowbox_model,
                **trainer_kwargs
            )


# =========================================================================
# Module 14: 便捷运行函数
# =========================================================================
def run_full_flowbox_pipeline(
    data_ctrl: np.ndarray,
    data_pert: np.ndarray,
    cond_embeddings: np.ndarray = None,
    gene_dim: int = None,
    num_iterations: int = 1000,
    ablation_iterations: int = 500,
    n_ablation_repeats: int = 5,
    batch_size: int = 256,
    gamma: float = 0.1,
    ranking_margin: float = 1.0,
    warmup_steps: int = 1000,
    ema_decay: float = 0.99,
    save_dir: str = './flowbox_full_results',
):
    os.makedirs(save_dir, exist_ok=True)

    if gene_dim is None:
        gene_dim = data_ctrl.shape[1]

    if cond_embeddings is None:
        cond_embeddings = np.zeros((1, 256))

    condition_dim = cond_embeddings.shape[-1]

    print("=" * 70)
    print("FlowBox Full Pipeline")
    print("=" * 70)

    # Step 1: Train Potential ON
    print("\nStep 1/5: Train Potential ON")
    model_enabled = FlowBoxModel(
        gene_dim=gene_dim,
        latent_dim=256,
        condition_dim=condition_dim,
        hidden_dims=(256, 256),
        gamma=gamma,
        enable_dissipation=True,
        use_latent_bottleneck=True,
    )
    trainer_enabled = FlowBoxTrainer(
        model=model_enabled,
        ranking_margin=ranking_margin,
        gamma=gamma,
        warmup_steps=warmup_steps,
        ema_decay=ema_decay,
    )

    sample_x = jnp.array(data_ctrl[:batch_size])
    sample_cond = jnp.broadcast_to(
        jnp.array(cond_embeddings[:1]),
        (batch_size, condition_dim)
    )
    trainer_enabled.init_model(sample_x, sample_cond)
    initial_params = jax.tree_util.tree_map(lambda x: x.copy(), trainer_enabled._params)

    trainer_enabled.train(
        data_ctrl, data_pert, cond_embeddings,
        num_iterations=num_iterations,
        batch_size=batch_size,
        save_dir=os.path.join(save_dir, 'enabled'),
    )

    # Step 2: Train Potential OFF
    print("\nStep 2/5: Train Potential OFF")
    model_disabled = FlowBoxModel(
        gene_dim=gene_dim,
        latent_dim=256,
        condition_dim=condition_dim,
        hidden_dims=(256, 256),
        gamma=0.0,
        enable_dissipation=False,
        use_latent_bottleneck=True,
    )
    trainer_disabled = FlowBoxTrainer(
        model=model_disabled,
        ranking_margin=0.0,
        warmup_steps=warmup_steps,
        ema_decay=ema_decay,
    )
    trainer_disabled.train(
        data_ctrl, data_pert, cond_embeddings,
        num_iterations=num_iterations,
        batch_size=batch_size,
        save_dir=os.path.join(save_dir, 'disabled'),
    )

    # Step 3: Gradient check
    print("\nStep 3/5: Gradient Flow Check")
    sample_batch = {
        'x_ctrl': jnp.array(data_ctrl[:32]),
        'x_pert': jnp.array(data_pert[:32]),
        't': jnp.ones(32) * 0.5,
        'cond_emb': jnp.broadcast_to(
            jnp.array(cond_embeddings[:1]), (32, condition_dim)
        ),
    }
    gradient_report = check_gradient_flow(trainer_enabled, sample_batch)

    # Step 4: Ablation
    print("\nStep 4/5: Ablation Experiment")
    ablation = AblationExperiment(
        data_ctrl, data_pert, cond_embeddings,
        gene_dim=gene_dim,
        condition_dim=condition_dim,
        n_repeats=n_ablation_repeats,
        warmup_steps=warmup_steps,
        ema_decay=ema_decay,
    )
    ablation.run(
        num_iterations=ablation_iterations,
        batch_size=batch_size,
        save_dir=os.path.join(save_dir, 'ablation'),
    )

    # Step 5: Focused core visualizations
    print("\nStep 5/5: Focused core visualizations")
    viz_dir = os.path.join(save_dir, 'visualizations')
    os.makedirs(viz_dir, exist_ok=True)

    plot_field_potential_2d(
        trainer_enabled, trainer_disabled,
        data_ctrl, data_pert,
        save_path=os.path.join(viz_dir, 'viz_01.png')
    )

    plot_3d_potential_landscape(
        trainer_enabled, data_ctrl, data_pert,
        initial_params=initial_params,
        save_path=os.path.join(viz_dir, 'viz_02.png')
    )

    plot_trajectory_decomposition(
        trainer_enabled, data_ctrl,
        save_path=os.path.join(viz_dir, 'viz_06.png')
    )

    print("\n" + "=" * 70)
    print("FlowBox Pipeline Complete!")
    print("=" * 70)
    print(f"Encoder grad: {'PASS' if gradient_report['encoder']['grad_norm_diss_only'] > 1e-10 else 'FAIL'}")
    print(f"Separation: {trainer_enabled.history['potential_separation'][-1]:.4f}")
    print(f"Separation Acc: {trainer_enabled.history['ranking_accuracy'][-1]:.2%}")
    print(f"Ablation p: {ablation.p_value_mse:.6f}")

    final_dir = trainer_enabled.history['learned_direction'][-1]
    final_w = trainer_enabled.history['direction_weight'][-1]
    if final_dir > 0:
        interp = "pert occupies HIGHER potential"
    elif final_dir < 0:
        interp = "pert occupies LOWER potential"
    else:
        interp = "no clear direction learned"
    print(f"Learned direction: {'pert>ctrl' if final_dir > 0 else 'ctrl>pert' if final_dir < 0 else 'unclear'}")
    print(f"Direction weight w = {final_w:.4f}")
    print(f"auto_weight_diss = {trainer_enabled.history['auto_weight_diss'][-1]:.4f}")
    print(f"auto_weight_recon = {trainer_enabled.history['auto_weight_recon'][-1]:.4f}")
    print(f"Interpretation: {interp}")
    print(f"Saved to: {save_dir}")

    return {
        'trainer_enabled': trainer_enabled,
        'trainer_disabled': trainer_disabled,
        'gradient_report': gradient_report,
        'ablation': ablation,
        'initial_params': initial_params,
    }

def plot_batch_consistency(
    trainer: FlowBoxTrainer,
    data_ctrl: np.ndarray,
    save_path: str = 'viz_07_batch_consistency.png',
    n_runs: int = 5,
    n_cells: int = 100,
):
    from sklearn.decomposition import PCA

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    pca = PCA(n_components=2)
    pca.fit(_subsample(data_ctrl, VIZ_MAX_POINTS))

    all_predictions = []
    for _ in range(n_runs):
        pred = trainer.predict(
            data_ctrl[:n_cells],
            np.zeros((1, trainer.model.condition_dim)),
            n_steps=50
        )
        all_predictions.append(pred)

    for run_idx, pred in enumerate(all_predictions):
        pred_2d = pca.transform(pred)
        axes[0].scatter(pred_2d[:, 0], pred_2d[:, 1],
                        alpha=0.3, s=10, label=f'Run {run_idx+1}')
    axes[0].set_title('Multi-run Distribution', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=8)
    axes[0].set_xlabel('PC1')
    axes[0].set_ylabel('PC2')

    all_preds_arr = np.array(all_predictions)
    variance_per_gene = np.var(all_preds_arr, axis=0).mean(axis=0)

    top_genes = np.argsort(variance_per_gene)[-50:]
    var_matrix = np.var(all_preds_arr[:, :, top_genes], axis=0)

    im = axes[1].imshow(var_matrix.T, aspect='auto', cmap='YlOrRd')
    axes[1].set_title('Variance Heatmap', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Cell')
    axes[1].set_ylabel('Gene')
    plt.colorbar(im, ax=axes[1], label='Variance')

    correlations = []
    for i in range(n_runs):
        for j in range(i+1, n_runs):
            corr = np.corrcoef(
                all_predictions[i].mean(axis=0),
                all_predictions[j].mean(axis=0)
            )[0, 1]
            correlations.append(corr)

    axes[2].bar(range(len(correlations)), correlations, color=ENABLED_COLOR, alpha=0.7)
    axes[2].axhline(y=np.mean(correlations), color='red', linestyle='--',
                    label=f'Mean={np.mean(correlations):.4f}')
    axes[2].set_title('Inter-run Correlation', fontsize=12, fontweight='bold')
    axes[2].set_xlabel('Pair')
    axes[2].set_ylabel('Corr')
    axes[2].set_ylim(0.9, 1.01)
    axes[2].legend()

    fig.suptitle('FlowBox: Batch Consistency', fontsize=14, fontweight='bold')
    plt.tight_layout()

    mat_path = save_path.replace('.png', '.mat')
    mat_data = {
        'predictions': all_preds_arr,
        'variance_per_gene': variance_per_gene,
        'correlations': np.array(correlations),
    }
    for ri, pred in enumerate(all_predictions):
        mat_data[f'pred_2d_run{ri+1}'] = pca.transform(pred)
    savemat(mat_path, mat_data)
    print(f"  MAT saved: {mat_path}")

    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ========================================================================
# Adaptive standalone extension (merged from guided_flow_adaptive_fixed_repaired.py)
# ========================================================================

# Keep handles to the original standalone implementations before overriding.
__base_get_model_params = _get_model_params
BaseFlowBoxModel = FlowBoxModel
BaseFlowBoxTrainer = FlowBoxTrainer


def _bounded_from_raw_np(raw, low, high):
    raw = np.asarray(raw, dtype=np.float32)
    return low + (high - low) / (1.0 + np.exp(-raw))


def _raw_from_bounded_np(value, low, high):
    span = max(float(high - low), 1e-6)
    p = np.clip((np.asarray(value, dtype=np.float32) - low) / span, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).astype(np.float32)


def _raw_to_direction_weight_np(raw, max_abs):
    raw = np.asarray(raw, dtype=np.float32)
    return max_abs / (1.0 + np.exp(-raw))


def _direction_weight_to_raw_np(w, max_abs):
    max_abs = max(float(max_abs), 1e-6)
    p = np.clip(np.asarray(w, dtype=np.float32) / max_abs, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).astype(np.float32)


def _get_model_params(trainer_or_params):
    """
    兼容：
    - trainer 对象（带 _params）
    - 顶层 param tree: {'model': ..., 'aux': ...}
    - 纯 model params 树
    - FrozenDict / dict
    """
    if trainer_or_params is None:
        return None

    if hasattr(trainer_or_params, "_params"):
        params = trainer_or_params._params
    else:
        params = trainer_or_params

    if params is None:
        return None

    if isinstance(params, (dict, flax.core.FrozenDict)):
        if 'model' in params:
            return params['model']
        return params

    # fallback to original helper for legacy objects
    return __base_get_model_params(trainer_or_params)


def _get_direction_weight_max_from_params(model, params):
    model_params = _get_model_params(params)
    if model_params is None:
        return float(getattr(model, 'direction_weight_max', 1.5))

    if isinstance(model_params, (dict, flax.core.FrozenDict)):
        if 'raw_direction_weight_max' in model_params:
            raw = float(np.asarray(model_params['raw_direction_weight_max']).reshape(-1)[0])
            low = float(getattr(model, 'direction_weight_max_min', 0.5))
            high = float(getattr(model, 'direction_weight_max_max', 2.5))
            return float(_bounded_from_raw_np(raw, low, high))
        if 'direction_weight_max' in model_params:
            return float(np.asarray(model_params['direction_weight_max']).reshape(-1)[0])

    return float(getattr(model, 'direction_weight_max', 1.5))


def _get_direction_weight_from_params(model, params):
    model_params = _get_model_params(params)
    if model_params is None:
        return float(getattr(model, 'direction_weight', 0.0))
    raw = float(np.asarray(model_params['raw_direction_weight']).reshape(-1)[0])
    max_abs = _get_direction_weight_max_from_params(model, params)
    return float(_raw_to_direction_weight_np(raw, max_abs))


def _prepare_plot_params(trainer):
    params = trainer._params
    if hasattr(params, 'unfreeze'):
        params = params.unfreeze()
    else:
        params = copy.deepcopy(dict(params))

    if isinstance(params, dict) and 'model' in params:
        params = copy.deepcopy(params['model'])

    max_abs = _get_direction_weight_max_from_params(trainer.model, trainer._params)

    has_raw = 'raw_direction_weight' in params
    has_w = 'direction_weight' in params

    if (not has_raw) and has_w:
        w = float(np.asarray(params['direction_weight']).reshape(-1)[0])
        raw = _direction_weight_to_raw_np(w, max_abs)
        params['raw_direction_weight'] = jnp.asarray([raw], dtype=jnp.float32)

    if (not has_w) and has_raw:
        raw = float(np.asarray(params['raw_direction_weight']).reshape(-1)[0])
        w = _raw_to_direction_weight_np(raw, max_abs).astype(np.float32)
        params['direction_weight'] = jnp.asarray([w], dtype=jnp.float32)

    if 'raw_direction_weight_max' in params and 'direction_weight_max' not in params:
        params['direction_weight_max'] = jnp.asarray([max_abs], dtype=jnp.float32)

    return params


def _current_direction_weight_robust(trainer):
    try:
        if hasattr(trainer, 'history') and 'direction_weight' in trainer.history and len(trainer.history['direction_weight']) > 0:
            return float(trainer.history['direction_weight'][-1])
    except Exception:
        pass
    return _get_direction_weight_from_params(trainer.model, trainer._params)


class FlowBoxModel(BaseFlowBoxModel):
    direction_weight_max: float = 1.50
    direction_weight_max_min: float = 0.50
    direction_weight_max_max: float = 2.50
    max_guidance_ratio: float = 0.45
    dynamic_guidance_ratio_min: float = 0.20
    dynamic_guidance_ratio_max: float = 0.70

    def setup(self):
        super().setup()
        init_raw_max = float(
            _raw_from_bounded_np(
                self.direction_weight_max,
                self.direction_weight_max_min,
                self.direction_weight_max_max,
            )
        )
        self.raw_direction_weight_max = self.param(
            'raw_direction_weight_max',
            lambda rng, shape: jnp.full(shape, init_raw_max, dtype=jnp.float32),
            (1,)
        )

    def direction_weight_max_value(self):
        return (
            self.direction_weight_max_min
            + (self.direction_weight_max_max - self.direction_weight_max_min)
            * nn.sigmoid(self.raw_direction_weight_max[0])
        )

    def direction_weight_value(self, direction_weight_max_override=None):
        if direction_weight_max_override is None:
            max_val = self.direction_weight_max_value()
        else:
            max_val = jnp.asarray(direction_weight_max_override, dtype=jnp.float32)
        return max_val * nn.sigmoid(self.raw_direction_weight[0])

    def __call__(
        self,
        x,
        t,
        cond_emb,
        training=False,
        return_components=False,
        direction_weight_max_override=None,
        max_guidance_ratio_override=None,
    ):
        if x.ndim == 1:
            x = x[None, :]
        if t.ndim == 0:
            t = t[None]
        elif t.ndim == 2 and t.shape[1] == 1:
            t = t.squeeze(1)
        batch_size = x.shape[0]
        if cond_emb.ndim == 1:
            cond_emb = cond_emb[None, :]
        if cond_emb.shape[0] != batch_size:
            cond_emb = jnp.broadcast_to(cond_emb[:1], (batch_size, cond_emb.shape[-1]))

        tokens, z, context, t_emb, token_aux = self.encode_tokens(
            x, t=t, cond_emb=cond_emb, training=training, return_aux=True
        )
        v_base_tokens, backbone_aux = self.flow_backbone(tokens, context, training=training)
        direction_weight_max = (
            self.direction_weight_max_value()
            if direction_weight_max_override is None
            else jnp.asarray(direction_weight_max_override, dtype=jnp.float32)
        )
        max_guidance_ratio = (
            jnp.asarray(self.max_guidance_ratio, dtype=jnp.float32)
            if max_guidance_ratio_override is None
            else jnp.asarray(max_guidance_ratio_override, dtype=jnp.float32)
        )
        direction_weight = self.direction_weight_value(direction_weight_max_override=direction_weight_max)

        if self.enable_dissipation:
            phi, potential_aux = self.potential_net(tokens, context, training=training, return_aux=True)
            grad_fn = jax.vmap(jax.grad(self._phi_from_tokens_single, argnums=0))
            grad_phi_tokens_raw = grad_fn(tokens, context)
            grad_phi_tokens = self.grad_proj(grad_phi_tokens_raw)
            gate, gate_aux = self.gate_net(tokens, context, training=training, return_aux=True)
            guided_delta_tokens = direction_weight * gate * grad_phi_tokens
            base_norm = jnp.linalg.norm(v_base_tokens.reshape(batch_size, -1), axis=-1, keepdims=True)
            guide_norm = jnp.linalg.norm(guided_delta_tokens.reshape(batch_size, -1), axis=-1, keepdims=True)
            max_guide_norm = max_guidance_ratio * (base_norm + 1e-6)
            clip_scale = jnp.minimum(1.0, max_guide_norm / (guide_norm + 1e-6))
            guided_delta_tokens = guided_delta_tokens * clip_scale[:, None, :]
            v_guided_tokens = v_base_tokens + guided_delta_tokens
        else:
            phi = jnp.zeros((batch_size,), dtype=jnp.float32)
            potential_aux = {'token_energy': jnp.zeros((batch_size, self.n_tokens), dtype=jnp.float32)}
            grad_phi_tokens_raw = jnp.zeros_like(tokens)
            grad_phi_tokens = jnp.zeros_like(tokens)
            gate = jnp.zeros_like(tokens)
            gate_aux = {'gate_score': jnp.zeros((batch_size,), dtype=jnp.float32)}
            clip_scale = jnp.ones((batch_size, 1), dtype=jnp.float32)
            guided_delta_tokens = jnp.zeros_like(tokens)
            v_guided_tokens = v_base_tokens

        v_base_refined = self.output_refiner(v_base_tokens, context, training=training)
        v_guided_refined = self.output_refiner(v_guided_tokens, context, training=training)

        v_base_gene, base_dec_aux = self.decoder(v_base_refined, context, training=training, return_aux=True)
        v_gene, guided_dec_aux = self.decoder(v_guided_refined, context, training=training, return_aux=True)
        v_guidance_gene = v_gene - v_base_gene

        guidance_ratio = jnp.linalg.norm(v_guidance_gene, axis=-1) / (jnp.linalg.norm(v_gene, axis=-1) + 1e-8)
        attr = self.attr_head(v_gene, v_base_gene, v_guidance_gene, gate, phi)

        if return_components:
            components = {
                'z': z,
                'tokens': tokens,
                'module_assign': token_aux.get('module_assign'),
                'v_base': jnp.mean(v_base_tokens, axis=1),
                'v_guided': jnp.mean(v_guided_tokens, axis=1),
                'v_base_tokens': v_base_tokens,
                'v_guided_tokens': v_guided_tokens,
                'guided_delta_tokens': guided_delta_tokens,
                'phi': phi,
                'token_phi': potential_aux.get('token_energy'),
                'grad_phi': jnp.mean(grad_phi_tokens, axis=1),
                'grad_phi_tokens': grad_phi_tokens,
                'grad_phi_raw': jnp.mean(grad_phi_tokens_raw, axis=1),
                'guidance_gate': gate,
                'gate_mean': gate_aux.get('gate_score'),
                'clip_scale_mean': jnp.mean(clip_scale),
                't_emb': t_emb,
                'context': context,
                'direction_weight': direction_weight,
                'direction_weight_max': direction_weight_max,
                'max_guidance_ratio': max_guidance_ratio,
                'scale_weights': backbone_aux.get('scale_weights'),
                'v_attended': jnp.mean(v_guided_refined, axis=1),
                'v_base_attended': jnp.mean(v_base_refined, axis=1),
                'v_base_gene': v_base_gene,
                'v_guidance_gene': v_guidance_gene,
                'guidance_ratio': guidance_ratio,
                'attribution_gene': attr['attribution_gene'],
                'attribution_score': attr['attribution_score'],
                'transition_score': attr['transition_score'],
                'decoder_base_direct': base_dec_aux.get('direct_gene'),
                'decoder_guided_direct': guided_dec_aux.get('direct_gene'),
            }
            return v_gene, components
        return v_gene


class FlowBoxTrainer(BaseFlowBoxTrainer):
    def __init__(
        self,
        model: FlowBoxModel,
        learning_rate: float = 2e-4,
        weight_decay: float = 1e-4,
        lambda_dissipation: float = None,
        lambda_reconstruction: float = None,
        lambda_w: float = None,
        ranking_margin: float = 1.0,
        gamma: float = 0.1,
        endpoint_alignment_weight: float = 0.35,
        gate_reg_weight: float = 0.015,
        rollout_steps_train: int = 6,
        warmup_steps: int = 2800,
        ema_decay: float = 0.99,
        seed: int = 42,
    ):
        super().__init__(
            model=model,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            lambda_dissipation=lambda_dissipation,
            lambda_reconstruction=lambda_reconstruction,
            lambda_w=lambda_w,
            ranking_margin=ranking_margin,
            gamma=gamma,
            endpoint_alignment_weight=endpoint_alignment_weight,
            gate_reg_weight=gate_reg_weight,
            rollout_steps_train=rollout_steps_train,
            warmup_steps=warmup_steps,
            ema_decay=ema_decay,
            seed=seed,
        )
        self.endpoint_weight_init = float(endpoint_alignment_weight)
        self.gate_reg_weight_init = float(gate_reg_weight)
        self.endpoint_weight_bounds = (0.05, 1.00)
        self.gate_reg_weight_bounds = (1e-4, 0.05)
        self.curriculum_ref_steps = max(1, int(warmup_steps))
        self._dynamic_guidance_ratio_cap = float(
            np.clip(
                getattr(model, 'max_guidance_ratio', 0.45),
                getattr(model, 'dynamic_guidance_ratio_min', 0.20),
                getattr(model, 'dynamic_guidance_ratio_max', 0.70),
            )
        )
        self._dynamic_release_threshold = 0.45
        self._fm_anchor = None
        self._last_gate_mean = 0.0
        self._last_fm_norm = 1.0
        self._last_state_score = 0.0
        self.history.update({
            'learned_endpoint_weight': [],
            'learned_gate_reg_weight': [],
            'learned_direction_weight_max': [],
            'dynamic_guidance_ratio_cap': [],
            'dynamic_release_threshold': [],
            'data_init_gate_bias': [],
        })

    def _make_param_tree(self, model_params):
        init_endpoint_raw = float(_raw_from_bounded_np(self.endpoint_weight_init, *self.endpoint_weight_bounds))
        init_gate_raw = float(_raw_from_bounded_np(self.gate_reg_weight_init, *self.gate_reg_weight_bounds))
        return {
            'model': model_params,
            'aux': {
                'log_var_diss': jnp.array(0.0, dtype=jnp.float32),
                'log_var_recon': jnp.array(0.0, dtype=jnp.float32),
                'raw_endpoint_weight': jnp.array(init_endpoint_raw, dtype=jnp.float32),
                'raw_gate_reg_weight': jnp.array(init_gate_raw, dtype=jnp.float32),
            }
        }

    def _bounded_weight(self, raw_value, bounds):
        low, high = bounds
        return low + (high - low) * jax.nn.sigmoid(raw_value)

    def _endpoint_weight_from_params(self, params):
        return self._bounded_weight(params['aux']['raw_endpoint_weight'], self.endpoint_weight_bounds)

    def _gate_reg_weight_from_params(self, params):
        return self._bounded_weight(params['aux']['raw_gate_reg_weight'], self.gate_reg_weight_bounds)

    def _direction_weight_max_from_params_jnp(self, params):
        low = float(getattr(self.model, 'direction_weight_max_min', 0.5))
        high = float(getattr(self.model, 'direction_weight_max_max', 2.5))
        raw = params['model']['raw_direction_weight_max'][0]
        return low + (high - low) * jax.nn.sigmoid(raw)

    def current_direction_weight_max(self, params=None):
        if params is None:
            params = self._params
        return _get_direction_weight_max_from_params(self.model, params)

    def current_direction_weight(self):
        return _get_direction_weight_from_params(self.model, self._params)

    def current_endpoint_weight(self, params=None):
        if params is None:
            params = self._params
        raw = float(np.asarray(params['aux']['raw_endpoint_weight']).reshape(-1)[0])
        return float(_bounded_from_raw_np(raw, *self.endpoint_weight_bounds))

    def current_gate_reg_weight(self, params=None):
        if params is None:
            params = self._params
        raw = float(np.asarray(params['aux']['raw_gate_reg_weight']).reshape(-1)[0])
        return float(_bounded_from_raw_np(raw, *self.gate_reg_weight_bounds))

    def _estimate_data_dependent_gate_bias(self, params, sample_x, sample_cond):
        try:
            sample_x = jnp.asarray(sample_x, dtype=jnp.float32)
            sample_cond = jnp.asarray(sample_cond, dtype=jnp.float32)
            if sample_x.ndim == 1:
                sample_x = sample_x[None, :]
            if sample_cond.ndim == 1:
                sample_cond = sample_cond[None, :]
            batch_n = int(min(sample_x.shape[0], 64))
            if batch_n <= 0:
                return -0.5
            x = sample_x[:batch_n]
            cond = sample_cond[:batch_n]
            if cond.shape[0] != batch_n:
                cond = jnp.broadcast_to(cond[:1], (batch_n, cond.shape[-1]))
            t = jnp.full((batch_n,), 0.5, dtype=jnp.float32)
            direction_max = self.current_direction_weight_max(params)
            _, comp = self.model.apply(
                {'params': _get_model_params(params)},
                x,
                t,
                cond,
                training=False,
                return_components=True,
                direction_weight_max_override=direction_max,
                max_guidance_ratio_override=self._dynamic_guidance_ratio_cap,
            )
            base_tokens = np.asarray(comp['v_base_tokens'])
            grad_tokens = np.asarray(comp['grad_phi_tokens'])
            base_norm = float(np.mean(np.linalg.norm(base_tokens.reshape(batch_n, -1), axis=-1)))
            grad_norm = float(np.mean(np.linalg.norm(grad_tokens.reshape(batch_n, -1), axis=-1)))
            desired_ratio = 0.12
            denom = max(direction_max * grad_norm, 1e-6)
            target_gate = np.clip(desired_ratio * base_norm / denom, 0.08, 0.35)
            return float(np.log(target_gate / (1.0 - target_gate)))
        except Exception:
            return -0.5

    def init_model(self, sample_x, sample_cond):
        print("[DEBUG GF0415.init_model] sample_x shape:", getattr(sample_x, "shape", None), "type:", type(sample_x))
        print("[DEBUG GF0415.init_model] sample_cond shape:", getattr(sample_cond, "shape", None), "type:", type(sample_cond))
        self._rng, init_rng, dropout_rng = jax.random.split(self._rng, 3)
        batch_size = sample_x.shape[0]
        sample_t = jnp.zeros((batch_size,), dtype=jnp.float32)
        variables = self.model.init(
            {'params': init_rng, 'dropout': dropout_rng},
            sample_x, sample_t, sample_cond,
            training=False
        )
        model_params = variables['params']
        self._params = flax.core.freeze(self._make_param_tree(model_params))

        data_gate_bias = self._estimate_data_dependent_gate_bias(self._params, sample_x, sample_cond)
        params_mut = flax.core.unfreeze(self._params)
        try:
            gate_bias = params_mut['model']['gate_net']['gate_fc2']['bias']
            params_mut['model']['gate_net']['gate_fc2']['bias'] = jnp.full_like(gate_bias, data_gate_bias)
        except Exception:
            pass
        self._params = flax.core.freeze(params_mut)
        self.history['data_init_gate_bias'].append(float(data_gate_bias))

        flat_params = flax.traverse_util.flatten_dict(self._params)
        flat_labels = {}
        for path in flat_params.keys():
            path_str = '/'.join(str(p) for p in path)
            if 'aux/log_var' in path_str or 'aux/raw_' in path_str:
                flat_labels[path] = 'aux'
            elif 'model/potential_net' in path_str or 'model/grad_proj' in path_str:
                flat_labels[path] = 'potential'
            elif 'model/gate_net' in path_str:
                flat_labels[path] = 'gate'
            elif 'model/tokenizer' in path_str or 'model/encoder_block' in path_str:
                flat_labels[path] = 'encoder'
            else:
                flat_labels[path] = 'default'
        label_tree = flax.traverse_util.unflatten_dict(flat_labels)
        label_tree = flax.core.freeze(label_tree)

        self._optimizer = optax.multi_transform(
            {
                'aux': optax.chain(optax.clip_by_global_norm(1.0), optax.adam(self.lr)),
                'potential': optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(self.lr * 1.8, weight_decay=self.wd)),
                'gate': optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(self.lr * 1.5, weight_decay=self.wd)),
                'encoder': optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(self.lr * 1.2, weight_decay=self.wd)),
                'default': optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(self.lr, weight_decay=self.wd)),
            },
            label_tree
        )
        self._opt_state = self._optimizer.init(self._params)
        self._initialized = True
        n_params = sum(x.size for x in jax.tree_util.tree_leaves(self._params))
        print(f"Model initialized, total params: {n_params:,}")
        print("MCFB + PGOA adaptive training")
        print(
            f"Learnable direction max init={self.current_direction_weight_max():.4f}, "
            f"data-init gate bias={data_gate_bias:.4f}, dynamic ratio cap init={self._dynamic_guidance_ratio_cap:.3f}"
        )
        return self._params

    def _flow_matching_loss(self, params, x_0, x_1, t, cond_emb, direction_weight_max, dynamic_ratio_cap, rng):
        t_expand = t[:, None]
        x_t = (1.0 - t_expand) * x_0 + t_expand * x_1
        v_target = x_1 - x_0
        v_pred = self.model.apply(
            {'params': params['model']},
            x_t, t, cond_emb,
            training=True,
            rngs={'dropout': rng},
            direction_weight_max_override=direction_weight_max,
            max_guidance_ratio_override=dynamic_ratio_cap,
        )
        return jnp.mean(jnp.mean((v_pred - v_target) ** 2, axis=-1))

    def _endpoint_alignment_loss(self, params, x_0, x_1, cond_emb, direction_weight_max, dynamic_ratio_cap, rng):
        x = x_0
        dt = 1.0 / float(self.rollout_steps_train)
        for i in range(self.rollout_steps_train):
            t = jnp.full((x.shape[0],), i * dt, dtype=jnp.float32)
            rng, step_rng = jax.random.split(rng)
            v = self.model.apply(
                {'params': params['model']},
                x, t, cond_emb,
                training=True,
                rngs={'dropout': step_rng},
                direction_weight_max_override=direction_weight_max,
                max_guidance_ratio_override=dynamic_ratio_cap,
            )
            x = x + dt * v
        return jnp.mean(jnp.mean((x - x_1) ** 2, axis=-1))

    def _gate_regularizer_and_stats(self, params, x_0, x_1, t, cond_emb, direction_weight_max, dynamic_ratio_cap, rng):
        x_t = (1.0 - t[:, None]) * x_0 + t[:, None] * x_1
        _, comp = self.model.apply(
            {'params': params['model']},
            x_t, t, cond_emb,
            training=True,
            rngs={'dropout': rng},
            return_components=True,
            direction_weight_max_override=direction_weight_max,
            max_guidance_ratio_override=dynamic_ratio_cap,
        )
        gate_mean = jnp.mean(comp['guidance_gate'])
        guidance_ratio_mean = jnp.mean(comp['guidance_ratio'])
        trans_score = jnp.mean(comp['transition_score'])
        attr_score = jnp.mean(comp['attribution_score'])
        clip_scale_mean = jnp.mean(comp.get('clip_scale_mean', jnp.array(1.0, dtype=jnp.float32)))

        gate_low = jnp.square(jnp.maximum(0.10 - gate_mean, 0.0))
        gate_high = jnp.square(jnp.maximum(gate_mean - 0.70, 0.0))
        ratio_high = jnp.square(jnp.maximum(guidance_ratio_mean - dynamic_ratio_cap, 0.0))
        reg = gate_low + 0.5 * gate_high + 2.0 * ratio_high

        return reg, {
            'gate_mean': gate_mean,
            'guidance_ratio_mean': guidance_ratio_mean,
            'transition_score': trans_score,
            'attribution_score': attr_score,
            'clip_scale_mean': clip_scale_mean,
            'dynamic_guidance_ratio_cap': dynamic_ratio_cap,
        }

    def _total_loss(self, params, batch, rng, ema_stats, aux_scale):
        rng1, rng2, rng3, rng4 = jax.random.split(rng, 4)
        x_ctrl = batch['x_ctrl']
        x_pert = batch['x_pert']
        t = batch['t']
        cond_emb = batch['cond_emb']

        direction_weight_max = self._direction_weight_max_from_params_jnp(params)
        endpoint_weight = self._endpoint_weight_from_params(params)
        gate_weight = self._gate_reg_weight_from_params(params)
        dynamic_ratio_cap = jnp.asarray(self._dynamic_guidance_ratio_cap, dtype=jnp.float32)

        loss_fm = self._flow_matching_loss(params, x_ctrl, x_pert, t, cond_emb, direction_weight_max, dynamic_ratio_cap, rng1)
        loss_end = self._endpoint_alignment_loss(params, x_ctrl, x_pert, cond_emb, direction_weight_max, dynamic_ratio_cap, rng2)

        fm_ref = jnp.maximum(jnp.asarray(ema_stats['fm'], dtype=jnp.float32), 1e-6)
        end_ref = jnp.maximum(jnp.asarray(ema_stats['recon'], dtype=jnp.float32), 1e-6)
        loss_fm_norm = loss_fm / jax.lax.stop_gradient(fm_ref)
        loss_end_norm = loss_end / jax.lax.stop_gradient(end_ref)

        if self.model.enable_dissipation:
            loss_diss_raw, diss_stats = self._dissipation_contrastive_loss(params, x_ctrl, x_pert, t, cond_emb, rng3)
            diss_ref = jnp.maximum(jnp.asarray(ema_stats['diss'], dtype=jnp.float32), 1e-6)
            loss_diss_norm = loss_diss_raw / jax.lax.stop_gradient(diss_ref)
            log_var_diss = params['aux']['log_var_diss']
            loss_diss_weighted = aux_scale * (jnp.exp(-log_var_diss) * loss_diss_norm + log_var_diss)
            auto_weight_diss = jnp.exp(-log_var_diss)
        else:
            loss_diss_raw = jnp.array(0.0, dtype=jnp.float32)
            loss_diss_norm = jnp.array(0.0, dtype=jnp.float32)
            loss_diss_weighted = jnp.array(0.0, dtype=jnp.float32)
            auto_weight_diss = jnp.array(0.0, dtype=jnp.float32)
            log_var_diss = jax.lax.stop_gradient(params['aux']['log_var_diss'])
            diss_stats = {
                'accuracy': jnp.array(0.0, dtype=jnp.float32),
                'separation': jnp.array(0.0, dtype=jnp.float32),
                'phi_ctrl_mean': jnp.array(0.0, dtype=jnp.float32),
                'phi_pert_mean': jnp.array(0.0, dtype=jnp.float32),
                'learned_direction': jnp.array(0.0, dtype=jnp.float32),
                'compactness': jnp.array(0.0, dtype=jnp.float32),
            }

        log_var_recon = params['aux']['log_var_recon']
        loss_end_weighted = aux_scale * endpoint_weight * (
            jnp.exp(-log_var_recon) * loss_end_norm + log_var_recon
        )
        auto_weight_recon = jnp.exp(-log_var_recon)

        gate_reg, gate_stats = self._gate_regularizer_and_stats(
            params, x_ctrl, x_pert, t, cond_emb, direction_weight_max, dynamic_ratio_cap, rng4
        )
        loss_total = loss_fm_norm + loss_diss_weighted + loss_end_weighted + gate_weight * gate_reg

        aux = {
            'loss_fm': loss_fm,
            'loss_fm_norm': loss_fm_norm,
            'loss_diss_raw': loss_diss_raw,
            'loss_recon_raw': loss_end,
            'loss_diss_norm': loss_diss_norm,
            'loss_recon_norm': loss_end_norm,
            'loss_diss_weighted': loss_diss_weighted,
            'loss_recon_weighted': loss_end_weighted,
            'auto_weight_diss': auto_weight_diss,
            'auto_weight_recon': auto_weight_recon,
            'log_var_diss': log_var_diss,
            'log_var_recon': log_var_recon,
            'direction_weight': direction_weight_max * jax.nn.sigmoid(params['model']['raw_direction_weight'][0]),
            'direction_weight_max': direction_weight_max,
            'endpoint_weight': endpoint_weight,
            'gate_reg_weight': gate_weight,
            'aux_warmup': jnp.asarray(aux_scale, dtype=jnp.float32),
            'loss_w_penalty': jnp.array(0.0, dtype=jnp.float32),
            **diss_stats,
            **gate_stats,
        }
        return loss_total, aux

    def _compute_aux_scale(self, step):
        if self._fm_anchor is None:
            return 0.05
        rel_improve = np.clip(1.0 - (self._ema_state.fm / max(self._fm_anchor, 1e-6)), 0.0, 1.0)
        gate_ready = np.clip(self._last_gate_mean / 0.18, 0.0, 1.0)
        stability = np.clip(1.0 - abs(self._last_fm_norm - 1.0), 0.0, 1.0)
        step_ready = np.clip((step + 1) / max(float(self.curriculum_ref_steps), 1.0), 0.0, 1.0)
        state_score = 0.45 * rel_improve + 0.20 * gate_ready + 0.20 * stability + 0.15 * step_ready
        self._last_state_score = float(state_score)
        aux_scale = 1.0 / (1.0 + np.exp(-10.0 * (state_score - self._dynamic_release_threshold)))
        return float(np.clip(aux_scale, 0.05, 1.0))

    def _update_dynamic_thresholds(self, aux_py):
        if self._fm_anchor is None:
            self._fm_anchor = max(float(aux_py['loss_fm']), 1e-6)
        self._last_gate_mean = float(aux_py.get('gate_mean', self._last_gate_mean))
        self._last_fm_norm = float(aux_py.get('loss_fm_norm', self._last_fm_norm))

        d = self.ema_decay
        fm_vol = abs(float(aux_py.get('loss_fm_norm', 1.0)) - 1.0)
        target_release = np.clip(0.22 + 0.45 * fm_vol, 0.20, 0.70)
        self._dynamic_release_threshold = d * self._dynamic_release_threshold + (1.0 - d) * float(target_release)

        target_ratio_cap = np.clip(
            1.30 * float(aux_py.get('guidance_ratio_mean', 0.0)) + 0.05,
            float(getattr(self.model, 'dynamic_guidance_ratio_min', 0.20)),
            float(getattr(self.model, 'dynamic_guidance_ratio_max', 0.70)),
        )
        self._dynamic_guidance_ratio_cap = (
            d * self._dynamic_guidance_ratio_cap + (1.0 - d) * float(target_ratio_cap)
        )

    def train(
        self,
        data_ctrl: np.ndarray,
        data_pert: np.ndarray,
        cond_embeddings: np.ndarray,
        num_iterations: int = 1000,
        batch_size: int = 256,
        log_freq: int = 50,
        save_dir: str = './flowbox_results',
        condition_sampler=None,
    ):
        os.makedirs(save_dir, exist_ok=True)
        if not self._initialized:
            if condition_sampler is not None:
                init_pack = condition_sampler(batch_size)
                if len(init_pack) == 4:
                    sample_x_np, _, sample_cond_np, _ = init_pack
                else:
                    sample_x_np, _, sample_cond_np = init_pack
                sample_x = jnp.array(sample_x_np)
                sample_cond = jnp.array(sample_cond_np)
            else:
                sample_x = jnp.array(data_ctrl[:batch_size])
                sample_cond = jnp.array(cond_embeddings[:1])
                sample_cond = jnp.broadcast_to(sample_cond, (sample_x.shape[0], sample_cond.shape[-1]))
            self.init_model(sample_x, sample_cond)

        print('=' * 70)
        print('Starting FlowBox-X Adaptive Training (MCFB + PGOA)')
        potential_status = 'ON' if self.model.enable_dissipation else 'OFF'
        print(f"Potential: {potential_status}")
        print(f'Adaptive curriculum ref steps: {self.curriculum_ref_steps}, EMA decay: {self.ema_decay}')
        print(f'Init endpoint weight: {self.endpoint_weight_init}, init gate reg: {self.gate_reg_weight_init}')
        print(f'Iterations: {num_iterations}, Batch: {batch_size}')
        sampler_status = 'ON' if condition_sampler is not None else 'OFF'
        print(f"Condition-aware sampler: {sampler_status}")
        print('=' * 70)

        n_ctrl = data_ctrl.shape[0]
        n_pert = data_pert.shape[0]
        start_time = time_module.time()

        for step in range(num_iterations):
            self._rng, step_rng, t_rng, idx_rng = jax.random.split(self._rng, 4)

            if condition_sampler is not None:
                batch_pack = condition_sampler(batch_size)
                if len(batch_pack) == 4:
                    x_ctrl_np, x_pert_np, cond_emb_np, _meta = batch_pack
                else:
                    x_ctrl_np, x_pert_np, cond_emb_np = batch_pack
                x_ctrl = jnp.array(x_ctrl_np)
                x_pert = jnp.array(x_pert_np)
                cond_emb = jnp.array(cond_emb_np)
                if cond_emb.ndim == 1:
                    cond_emb = jnp.broadcast_to(cond_emb[None, :], (batch_size, cond_emb.shape[-1]))
            else:
                idx_ctrl = jax.random.randint(idx_rng, (batch_size,), 0, n_ctrl)
                idx_pert = jax.random.randint(jax.random.fold_in(idx_rng, 1), (batch_size,), 0, n_pert)
                x_ctrl = jnp.array(data_ctrl[np.asarray(idx_ctrl)])
                x_pert = jnp.array(data_pert[np.asarray(idx_pert)])
                cond_idx = jax.random.randint(jax.random.fold_in(idx_rng, 2), (batch_size,), 0, cond_embeddings.shape[0])
                cond_emb = jnp.array(cond_embeddings[np.asarray(cond_idx)])

            t = jax.random.uniform(t_rng, (batch_size,), minval=0.0, maxval=1.0)
            batch = {'x_ctrl': x_ctrl, 'x_pert': x_pert, 't': t, 'cond_emb': cond_emb}
            aux_scale = self._compute_aux_scale(step)

            def loss_wrapper(p):
                return self._total_loss(p, batch, step_rng, self._ema_state.__dict__, aux_scale)

            (loss, aux), grads = jax.value_and_grad(loss_wrapper, has_aux=True)(self._params)
            grads, grad_norm = self._safe_grads(grads)
            updates, self._opt_state = self._optimizer.update(grads, self._opt_state, self._params)
            self._params = optax.apply_updates(self._params, updates)

            aux_py = {k: float(np.asarray(v)) for k, v in aux.items()}
            self._ema_state.fm = self.ema_decay * self._ema_state.fm + (1 - self.ema_decay) * aux_py['loss_fm']
            self._ema_state.diss = self.ema_decay * self._ema_state.diss + (1 - self.ema_decay) * max(aux_py['loss_diss_raw'], 1e-8)
            self._ema_state.recon = self.ema_decay * self._ema_state.recon + (1 - self.ema_decay) * aux_py['loss_recon_raw']
            self._update_dynamic_thresholds(aux_py)

            self.history['loss_total'].append(float(loss))
            self.history['loss_fm'].append(aux_py['loss_fm'])
            self.history['loss_fm_norm'].append(aux_py['loss_fm_norm'])

            # canonical raw names
            self.history['loss_diss_raw'].append(aux_py['loss_diss_raw'])
            self.history['loss_recon_raw'].append(aux_py['loss_recon_raw'])

            # canonical normalized names
            self.history['loss_diss_norm'].append(aux_py['loss_diss_norm'])
            self.history['loss_recon_norm'].append(aux_py['loss_recon_norm'])

            # weighted
            self.history['loss_diss_weighted'].append(aux_py['loss_diss_weighted'])
            self.history['loss_recon_weighted'].append(aux_py['loss_recon_weighted'])
            self.history['loss_w_penalty'].append(0.0)

            # backward-compatible aliases
            self.history['loss_dissipation'].append(aux_py['loss_diss_raw'])
            self.history['loss_reconstruction'].append(aux_py['loss_recon_raw'])
            self.history['loss_dissipation_norm'].append(aux_py['loss_diss_norm'])
            self.history['loss_reconstruction_norm'].append(aux_py['loss_recon_norm'])

            # gradients / metrics
            self.history['ranking_accuracy'].append(aux_py.get('accuracy', 0.0))
            self.history['grad_norm_encoder'].append(aux_py.get('grad_norm_encoder', 0.0))
            self.history['grad_norm_dissipation'].append(aux_py.get('grad_norm_dissipation', 0.0))
            self.history['grad_norm_total'].append(float(np.asarray(grad_norm)))
            self.history['grad_norm_direction_weight'].append(self._param_grad_norm(grads, ['model', 'raw_direction_weight']))
            self.history['grad_norm_decoder'].append(self._module_grad_norm(grads, ['decoder']))

            # potential / direction
            self.history['potential_separation'].append(aux_py.get('separation', 0.0))
            phi_ctrl = aux_py.get('phi_ctrl_mean', 0.0)
            phi_pert = aux_py.get('phi_pert_mean', 0.0)
            self.history['phi_ctrl_mean'].append(phi_ctrl)
            self.history['phi_pert_mean'].append(phi_pert)
            self.history['potential_ctrl_mean'].append(phi_ctrl)
            self.history['potential_pert_mean'].append(phi_pert)
            self.history['compactness'].append(aux_py.get('compactness', 0.0))
            self.history['potential_compactness'].append(aux_py.get('compactness', 0.0))
            self.history['learned_direction'].append(aux_py.get('learned_direction', 0.0))
            self.history['direction_weight'].append(aux_py.get('direction_weight', 0.0))

            # adaptive weights
            self.history['auto_weight_diss'].append(aux_py.get('auto_weight_diss', 0.0))
            self.history['auto_weight_recon'].append(aux_py.get('auto_weight_recon', 0.0))
            self.history['log_var_diss'].append(aux_py.get('log_var_diss', 0.0))
            self.history['log_var_recon'].append(aux_py.get('log_var_recon', 0.0))
            self.history['aux_warmup'].append(aux_py.get('aux_warmup', 0.0))
            self.history['endpoint_alignment'].append(aux_py.get('loss_recon_raw', 0.0))
            self.history['gate_mean'].append(aux_py.get('gate_mean', 0.0))
            self.history['guidance_ratio_mean'].append(aux_py.get('guidance_ratio_mean', 0.0))
            self.history['clip_scale_mean'].append(aux_py.get('clip_scale_mean', 1.0))

            # transition / attribution
            self.history['transition_score'].append(aux_py.get('transition_score', 0.0))
            self.history['attribution_score'].append(aux_py.get('attribution_score', 0.0))

            # adaptive trainer-specific traces
            self.history['learned_endpoint_weight'].append(aux_py.get('endpoint_weight', 0.0))
            self.history['learned_gate_reg_weight'].append(aux_py.get('gate_reg_weight', 0.0))
            self.history['learned_direction_weight_max'].append(aux_py.get('direction_weight_max', float(self.model.direction_weight_max)))
            self.history['dynamic_guidance_ratio_cap'].append(getattr(self, '_dynamic_guidance_ratio_cap', 0.0))
            self.history['dynamic_release_threshold'].append(getattr(self, '_dynamic_release_threshold', 0.0))

            elapsed = time_module.time() - start_time
            if step % log_freq == 0 or step == num_iterations - 1:
                route = 'pert' if aux_py.get('learned_direction', 0.0) > 0 else 'ctrl'
                print(
                    f"[{step:5d}/{num_iterations}] "
                    f"L={float(np.asarray(loss)):.4f} | "
                    f"FM={aux_py['loss_fm']:.4f} | "
                    f"Pot(raw/norm/w)={aux_py['loss_diss_raw']:.4f}/{aux_py['loss_diss_norm']:.4f}/{aux_py['auto_weight_diss']:.4f} | "
                    f"End(raw/norm/w)={aux_py['loss_recon_raw']:.4f}/{aux_py['loss_recon_norm']:.4f}/{aux_py['endpoint_weight']:.4f} | "
                    f"auto_w(d/e)={aux_py['auto_weight_diss']:.3f}/{aux_py['auto_weight_recon']:.3f} | "
                    f"w={aux_py['direction_weight']:.3f}->{route} | "
                    f"wmax={aux_py['direction_weight_max']:.3f} | "
                    f"endW={aux_py['endpoint_weight']:.3f} | "
                    f"gateW={aux_py['gate_reg_weight']:.4f} | "
                    f"cap={self._dynamic_guidance_ratio_cap:.3f} | "
                    f"relThr={self._dynamic_release_threshold:.3f} | "
                    f"SepAcc={aux_py.get('accuracy', 0.0):.1%} | "
                    f"Sep={aux_py.get('separation', 0.0):.3f} | "
                    f"Gate={aux_py.get('gate_mean', 0.0):.3f} | "
                    f"GuideR={aux_py.get('guidance_ratio_mean', 0.0):.3f} | "
                    f"Clip={aux_py.get('clip_scale_mean', 1.0):.3f} | "
                    f"aux={aux_scale:.2f} | "
                    # f"∇enc={self.history['grad_norm_encoder'][-1]:.2f} | "
                    # f"∇pot={self.history['grad_norm_dissipation'][-1]:.2f} | "
                    f"{elapsed:.0f}s"
                )

        final_dir = self.history['learned_direction'][-1] if self.history['learned_direction'] else 0
        print(f"\nTraining complete! {time_module.time() - start_time:.0f}s")
        if self.model.enable_dissipation:
            effective = self.current_direction_weight() * final_dir
            phi_order = 'Phi(pert) > Phi(ctrl)' if final_dir > 0 else 'Phi(ctrl) > Phi(pert)' if final_dir < 0 else 'unclear'
            helpful = 'ALIGNED' if effective > 0 else 'OPPOSED' if effective < 0 else 'UNCLEAR'
            print(f'Potential ordering: {phi_order}')
            print(f'Direction weight w = {self.current_direction_weight():.4f}')
            print(f'Learned direction max = {self.current_direction_weight_max():.4f}')
            print(f'Learned endpoint weight = {self.current_endpoint_weight():.4f}')
            print(f'Learned gate reg weight = {self.current_gate_reg_weight():.5f}')
            print(f'Dynamic guidance cap = {self._dynamic_guidance_ratio_cap:.4f}')
            print(f'Dynamic release threshold = {self._dynamic_release_threshold:.4f}')
            print(f'Guidance: {helpful}')
            print(f"Learned auto_weight_diss = {self.history['auto_weight_diss'][-1]:.4f}")
            print(f"Learned auto_weight_recon = {self.history['auto_weight_recon'][-1]:.4f}")

        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
            json.dump({k: [float(vi) for vi in v] for k, v in self.history.items()}, f)
        try:
            self.save_checkpoint(
                os.path.join(save_dir, 'last_model.pkl'),
                extra={
                    'final_loss': float(self.history['loss_total'][-1]) if self.history['loss_total'] else None,
                    'direction_weight_final': float(self.current_direction_weight()) if hasattr(self, 'current_direction_weight') else None,
                    'history_len': int(len(self.history['loss_total'])),
                },
            )
        except Exception as e:
            print(f'Warning: failed to save last checkpoint: {e}')
        return self._params

    def predict(self, x_source, cond_emb, n_steps=100):
        dt = 1.0 / n_steps
        x = jnp.array(x_source)
        cond = jnp.array(cond_emb)
        if cond.ndim == 1:
            cond = cond[None, :]
        if cond.shape[0] != x.shape[0]:
            cond = jnp.broadcast_to(cond[:1], (x.shape[0], cond.shape[-1]))
        predict_rng = jax.random.PRNGKey(42)
        direction_max = self.current_direction_weight_max()
        dynamic_cap = float(self._dynamic_guidance_ratio_cap)
        for i in range(n_steps):
            t = jnp.full((x.shape[0],), i * dt, dtype=jnp.float32)
            v = self.model.apply(
                {'params': _get_model_params(self)},
                x, t, cond,
                training=False,
                rngs={'dropout': predict_rng},
                direction_weight_max_override=direction_max,
                max_guidance_ratio_override=dynamic_cap,
            )
            x = x + dt * v
        return np.array(x)


__all__ = [name for name in globals() if not name.startswith('_')]
