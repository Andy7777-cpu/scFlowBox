"""Norman2019 training. The archived Pot_woGateReg recipe is V9 in the paper."""

import copy
import time

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

from train_eval_norman_h100 import FlowBoxModel, FlowBoxTrainer, filter_kwargs
from train_step import make_multicond_jit_step


ENDPOINT_WEIGHT = 0.35

# The gate flag controls the auxiliary regularizer, not the adaptive gating network.
VARIANTS = {   # pot = potential branch, end = endpoint alignment, gate = gate regulariser, R = Euler steps in training
    "FM_only":        dict(pot=False, end=False, gate=False, R=2),
    "FM_End":         dict(pot=False, end=True,  gate=False, R=2),
    "Pot_woEnd":      dict(pot=True,  end=False, gate=True,  R=2),
    "Full_R2":        dict(pot=True,  end=True,  gate=True,  R=2),
    "Full_R4":        dict(pot=True,  end=True,  gate=True,  R=4),
    "Full_woGateReg": dict(pot=True,  end=True,  gate=False, R=2),
    "Pot_woGateReg":  dict(pot=True,  end=False, gate=False, R=2),
}


def build(variant, train_index, cond_dim, *, schedule_steps, seed=1, K_conds=8, cells_per_cond=32,
          learning_rate=5e-4, weight_decay=1e-2):
    v = VARIANTS[variant]
    gene_dim = int(train_index["X"].shape[1])
    model_kwargs = filter_kwargs(FlowBoxModel, dict(
        gene_dim=gene_dim, condition_dim=cond_dim, latent_dim=gene_dim,
        n_tokens=16, token_dim=32, num_flow_layers=4, num_potential_layers=3, num_heads=4, num_scales=3,
        enable_dissipation=v["pot"], gamma=0.1 if v["pot"] else 0.0, cond_dropout_rate=0.0, dropout_rate=0.05,
        direction_weight_max=1.5, max_guidance_ratio=0.45,
    ))
    model = FlowBoxModel(**model_kwargs)
    trainer_kwargs = filter_kwargs(FlowBoxTrainer, dict(
        model=model, learning_rate=learning_rate, weight_decay=weight_decay, ranking_margin=1.0,
        gamma=0.5 if v["pot"] else 0.0,
        endpoint_alignment_weight=ENDPOINT_WEIGHT if v["end"] else 0.05,
        gate_reg_weight=0.015 if v["gate"] else 1e-4,
        rollout_steps_train=v["R"], warmup_steps=max(200, schedule_steps // 4), ema_decay=0.99, seed=seed,
    ))
    trainer = FlowBoxTrainer(**trainer_kwargs)

    X_all = train_index["X"]
    ctrl_idx = train_index["ctrl_idx"]
    conds = train_index["conditions"]
    pert_by_cond = [train_index["pert_by_cond"][c] for c in conds]
    emb_by_cond = np.stack([train_index["cond_to_emb"][c] for c in conds], axis=0).astype(np.float32)
    n_conds = len(conds)
    rng_np = np.random.default_rng(seed)

    def sample_k_batch():
        cis = rng_np.choice(n_conds, size=K_conds, replace=n_conds < K_conds)
        x0_list, x1_list, ce_list = [], [], []
        for ci in cis:
            pidx_pool = pert_by_cond[int(ci)]
            c_sel = rng_np.choice(ctrl_idx, size=cells_per_cond, replace=len(ctrl_idx) < cells_per_cond)
            p_sel = rng_np.choice(pidx_pool, size=cells_per_cond, replace=len(pidx_pool) < cells_per_cond)
            x0_list.append(X_all[c_sel])
            x1_list.append(X_all[p_sel])
            ce_list.append(np.repeat(emb_by_cond[int(ci)][None, :], cells_per_cond, axis=0))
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
    ema_beta = jnp.asarray(0.995, dtype=jnp.float32)

    @jax.jit
    def update_ema(ep, p):
        return jax.tree_util.tree_map(lambda a, b: ema_beta * a + (1.0 - ema_beta) * b, ep, p)

    step_fn = make_multicond_jit_step(trainer, use_endpoint=v["end"], use_gate_reg=v["gate"])
    n_params = int(sum(x.size for x in jax.tree_util.tree_leaves(trainer._params)))
    return dict(trainer=trainer, step_fn=step_fn, lr_sched=lr_sched, sample_k_batch=sample_k_batch,
                update_ema=update_ema, K=K_conds, C=cells_per_cond, n_params=n_params, cfg=v)


def pct(a, q):
    return float(np.percentile(np.asarray(a, float), q))


def train_variant(train_index, cond_dim, variant, *, schedule_steps, total_steps=None, seed=1, eval_at=(),
                  evaluate=None, log_freq=1000, bench_steps=0):
    """Evaluate EMA parameters after training. Optional timing uses separate updates."""
    if total_steps is None:
        total_steps = schedule_steps
    b = build(variant, train_index, cond_dim, schedule_steps=schedule_steps, seed=seed)
    trainer, step_fn, lr_sched = b["trainer"], b["step_fn"], b["lr_sched"]
    sample_k_batch, update_ema = b["sample_k_batch"], b["update_ema"]
    K_conds, cells_per_cond = b["K"], b["C"]
    v = b["cfg"]
    print(f"[{variant}] pot={v['pot']} end={v['end']} (weight {ENDPOINT_WEIGHT}, R={v['R']}) gate_penalty={v['gate']} | "
          f"params {b['n_params']:,} | schedule {schedule_steps}, loop {total_steps}, seed {seed}", flush=True)

    ema_params = trainer._params
    pending = []
    t0 = time.perf_counter()
    results = {}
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

        if step == 0:
            jax.block_until_ready(loss)
            compile_sec = time.perf_counter() - t0
            t_steady = time.perf_counter()
        if step < 20 or (step % 10 == 0) or (step == total_steps - 1):
            aux_py = {k: float(np.asarray(x)) for k, x in aux.items()}
            d = trainer.ema_decay
            trainer._ema_state.fm = d * trainer._ema_state.fm + (1 - d) * aux_py["loss_fm"]
            trainer._ema_state.diss = d * trainer._ema_state.diss + (1 - d) * max(aux_py["loss_diss_raw"], 1e-8)
            trainer._ema_state.recon = d * trainer._ema_state.recon + (1 - d) * max(aux_py["loss_recon_raw"], 1e-8)
            trainer._update_dynamic_thresholds(aux_py)
        if step == 0 or (step + 1) % log_freq == 0 or step == total_steps - 1:
            if not np.isfinite(float(loss)):
                raise FloatingPointError(f"Non-finite loss at update {step + 1}")
            jax.block_until_ready(loss)
            print(f"  [step {step + 1:5d}/{total_steps}] L={float(loss):.4f} FM={float(aux['loss_fm']):.4f} "
                  f"Pot={float(aux['loss_diss_raw']):.4f} End={float(aux['loss_recon_raw']):.4f} "
                  f"lr={float(lr_sched(jnp.minimum(step, 10**9))):.2e} "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)

        if (step + 1) in eval_at:          # evaluated after the loop, so that the timings cover training only
            pending.append((step + 1, ema_params))

    jax.block_until_ready(trainer._params)
    steady_sec = time.perf_counter() - t_steady
    total_sec = time.perf_counter() - t0

    # the training step alone: 10 untimed, then `bench_steps` timed updates of the trained model on a fixed batch
    step_ms = []
    if bench_steps > 0:
        x0_b, x1_b, ce_b = sample_k_batch()
        x0_b, x1_b, ce_b = jnp.asarray(x0_b), jnp.asarray(x1_b), jnp.asarray(ce_b)
        t_b = jax.random.uniform(jax.random.PRNGKey(seed + 104729), (K_conds, cells_per_cond), minval=0.0, maxval=1.0)
        keys = jax.random.split(jax.random.PRNGKey(seed + 7919), 10 + bench_steps)
        aux_scale = jnp.asarray(trainer._compute_aux_scale(total_steps), dtype=jnp.float32)
        dyn_cap = jnp.asarray(trainer._dynamic_guidance_ratio_cap, dtype=jnp.float32)
        p, s = trainer._params, trainer._opt_state
        for i in range(10 + bench_steps):
            tb = time.perf_counter()
            p, s, loss, aux, _ = step_fn(
                p, s, x0_b, x1_b, t_b, ce_b, keys[i],
                jnp.asarray(trainer._ema_state.fm, dtype=jnp.float32),
                jnp.asarray(trainer._ema_state.diss, dtype=jnp.float32),
                jnp.asarray(trainer._ema_state.recon, dtype=jnp.float32), aux_scale, dyn_cap)
            jax.block_until_ready(loss)
            if i >= 10:
                step_ms.append(1000.0 * (time.perf_counter() - tb))
    timing = {
        "variant": variant, "seed": int(seed),
        "cfg": {k: (bool(x) if isinstance(x, bool) else int(x)) for k, x in v.items()},
        "endpoint_weight": ENDPOINT_WEIGHT if v["end"] else 0.0, "n_params": b["n_params"],
        "schedule_steps": int(schedule_steps), "total_steps": int(total_steps),
        "compile_sec": float(compile_sec), "steady_sec": float(steady_sec), "total_sec": float(total_sec),
        "wall_ms_per_step": float(1000.0 * steady_sec / (total_steps - 1)) if total_steps > 1 else None,
        "step_ms": {"n": len(step_ms), "mean": float(np.mean(step_ms)) if step_ms else None,
                    "median": pct(step_ms, 50) if step_ms else None, "p10": pct(step_ms, 10) if step_ms else None,
                    "p90": pct(step_ms, 90) if step_ms else None},
        "learned_endpoint_weight": float(trainer.current_endpoint_weight()) if v["end"] else 0.0,
        "learned_gate_reg_weight": float(trainer.current_gate_reg_weight()) if v["gate"] else 0.0,
    }
    for step, ep in pending:
        tr = copy.copy(trainer)
        tr._params = ep
        t1 = time.perf_counter()
        results[step] = evaluate(tr, step)
        print(f"  [eval after step {step}] done in {time.perf_counter() - t1:.0f}s", flush=True)
    return results, timing
