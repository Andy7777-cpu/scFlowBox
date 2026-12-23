"""JIT loss and optimizer step shared by Norman2019 and SciPlex3."""

import jax
import jax.numpy as jnp
import optax


def make_multicond_jit_step(trainer, use_endpoint=True, use_gate_reg=True):
    """
    Average the FlowBoxTrainer loss over K conditions per optimizer step.
    Each condition k keeps its own batch (x_ctrl[k], x_pert[k], t[k], cond_emb[k]) so
    _dissipation_contrastive_loss operates strictly within each condition (exact gf0415 semantics),
    while gradients are averaged across K conditions before the optimizer update.
    """
    enable_diss = bool(trainer.model.enable_dissipation)

    def single_cond_loss(params, x_ctrl, x_pert, t, cond_emb, rng, ema_fm, ema_diss, ema_recon, aux_scale, dyn_cap):
        rng1, rng2, rng3, rng4 = jax.random.split(rng, 4)
        direction_weight_max = trainer._direction_weight_max_from_params_jnp(params)
        endpoint_weight = trainer._endpoint_weight_from_params(params) if use_endpoint else jnp.array(0.0, dtype=jnp.float32)
        gate_weight = trainer._gate_reg_weight_from_params(params) if use_gate_reg else jnp.array(0.0, dtype=jnp.float32)

        loss_fm = trainer._flow_matching_loss(params, x_ctrl, x_pert, t, cond_emb, direction_weight_max, dyn_cap, rng1)
        loss_fm_norm = loss_fm / jax.lax.stop_gradient(jnp.maximum(ema_fm, 1e-6))

        if use_endpoint:
            loss_end = trainer._endpoint_alignment_loss(params, x_ctrl, x_pert, cond_emb, direction_weight_max, dyn_cap, rng2)
            loss_end_norm = loss_end / jax.lax.stop_gradient(jnp.maximum(ema_recon, 1e-6))
            log_var_recon = params["aux"]["log_var_recon"]
            loss_end_weighted = aux_scale * endpoint_weight * (jnp.exp(-log_var_recon) * loss_end_norm + log_var_recon)
        else:
            loss_end = jnp.array(0.0, dtype=jnp.float32)
            loss_end_weighted = jnp.array(0.0, dtype=jnp.float32)

        if enable_diss:
            loss_diss_raw, diss_stats = trainer._dissipation_contrastive_loss(params, x_ctrl, x_pert, t, cond_emb, rng3)
            loss_diss_norm = loss_diss_raw / jax.lax.stop_gradient(jnp.maximum(ema_diss, 1e-6))
            log_var_diss = params["aux"]["log_var_diss"]
            loss_diss_weighted = aux_scale * (jnp.exp(-log_var_diss) * loss_diss_norm + log_var_diss)
        else:
            loss_diss_raw = jnp.array(0.0, dtype=jnp.float32)
            loss_diss_weighted = jnp.array(0.0, dtype=jnp.float32)
            diss_stats = {"accuracy": jnp.array(0.0, dtype=jnp.float32), "separation": jnp.array(0.0, dtype=jnp.float32)}

        if use_gate_reg and enable_diss:
            gate_reg, gate_stats = trainer._gate_regularizer_and_stats(
                params, x_ctrl, x_pert, t, cond_emb, direction_weight_max, dyn_cap, rng4
            )
            loss_gate = gate_weight * gate_reg
        else:
            loss_gate = jnp.array(0.0, dtype=jnp.float32)
            gate_stats = {"gate_mean": jnp.array(0.0, dtype=jnp.float32), "guidance_ratio_mean": jnp.array(0.0, dtype=jnp.float32)}

        loss_total = loss_fm_norm + loss_diss_weighted + loss_end_weighted + loss_gate
        aux = {
            "loss_fm": loss_fm,
            "loss_fm_norm": loss_fm_norm,
            "loss_diss_raw": loss_diss_raw,
            "loss_recon_raw": loss_end,
            "accuracy": diss_stats["accuracy"],
            "separation": diss_stats["separation"],
            "gate_mean": gate_stats["gate_mean"],
            "guidance_ratio_mean": gate_stats["guidance_ratio_mean"],
            "direction_weight": direction_weight_max * jax.nn.sigmoid(params["model"]["raw_direction_weight"][0]),
        }
        return loss_total, aux

    def batch_loss_fn(params, x_ctrl_k, x_pert_k, t_k, cond_k, rngs_k, ema_fm, ema_diss, ema_recon, aux_scale, dyn_cap):
        losses, auxs = jax.vmap(
            single_cond_loss,
            in_axes=(None, 0, 0, 0, 0, 0, None, None, None, None, None),
        )(params, x_ctrl_k, x_pert_k, t_k, cond_k, rngs_k, ema_fm, ema_diss, ema_recon, aux_scale, dyn_cap)
        loss_mean = jnp.mean(losses)
        aux_mean = jax.tree_util.tree_map(jnp.mean, auxs)
        return loss_mean, aux_mean

    @jax.jit
    def step_fn(params, opt_state, x_ctrl_k, x_pert_k, t_k, cond_k, rng, ema_fm, ema_diss, ema_recon, aux_scale, dyn_cap):
        K = x_ctrl_k.shape[0]
        rngs_k = jax.random.split(rng, K)
        (loss, aux), grads = jax.value_and_grad(batch_loss_fn, has_aux=True)(
            params, x_ctrl_k, x_pert_k, t_k, cond_k, rngs_k, ema_fm, ema_diss, ema_recon, aux_scale, dyn_cap
        )
        grads, grad_norm = trainer._safe_grads(grads)
        updates, new_opt_state = trainer._optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt_state, loss, aux, grad_norm

    return step_fn
