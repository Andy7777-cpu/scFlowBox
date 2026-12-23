"""Train one fixed-budget zebrafish holdout and export aligned predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .analyze import CONDITIONS, STEPS, checked


def embedding(condition):
    """Match the fixed 16-dimensional encoding in the original training script."""
    def vector(key, size):
        seed = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)
        v = np.random.RandomState(seed).randn(size).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-8)

    g1, g2, stage = condition.split("_")
    t = int(stage) / 48.0
    time = [f((2**k) * np.pi * t) for k in range(4) for f in (np.sin, np.cos)]
    v = np.concatenate([vector("gene::" + g1, 2), vector("gene::" + g2, 2),
                        vector("pair::" + "::".join(sorted((g1, g2))), 4), time]).astype(np.float32)
    return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


def prepare(x, labels, controls, condition, seed, source_seed):
    """Use the held-out size for inference. Never sample held-out rows for training."""
    target = np.flatnonzero(labels == condition)
    if not len(target) or controls[target].any():
        raise ValueError("Expected held-out perturbed cells")
    pools = {}
    by_stage = {}
    for name in np.unique(labels):
        idx = np.flatnonzero(labels == name)
        if np.any(controls[idx] != controls[idx[0]]):
            raise ValueError(f"Inconsistent control labels for {name}")
        stage = name.rsplit("_", 1)[-1]
        if controls[idx[0]]:
            by_stage.setdefault(stage, []).append(idx)
        elif name != condition:
            pools[name] = idx
    matched = {k: np.sort(np.concatenate(v)) for k, v in by_stage.items()}
    source = matched.get(condition.rsplit("_", 1)[-1])
    if source is None or len(source) < len(target) or not pools:
        raise ValueError("Insufficient matched controls or training conditions")
    if len(source) > len(target):
        source = np.sort(np.random.default_rng(source_seed).choice(source, len(target), replace=False))
    all_controls = np.flatnonzero(controls)
    all_pert = np.flatnonzero(~controls & (labels != condition))
    names = sorted(pools)
    vectors = np.stack([embedding(n) for n in names])
    rng = np.random.RandomState(seed)

    def sample(size):
        i = rng.randint(len(names))
        name = names[i]
        pert = pools[name]
        ctrl = matched.get(name.rsplit("_", 1)[-1], all_controls)
        p = rng.choice(pert, size, replace=len(pert) < size)
        c = rng.choice(ctrl, size, replace=len(ctrl) < size)
        return x[c], x[p], np.repeat(vectors[i:i + 1], size, axis=0)

    return source, target, sample, all_controls, all_pert, vectors


def make_trainer(seed):
    import jax.numpy as jnp
    from scflowbox.gf0415 import FlowBoxModel, FlowBoxTrainer

    class RevisionTrainer(FlowBoxTrainer):
        def _endpoint_alignment_loss(self, *args, **kwargs):
            return jnp.zeros((), dtype=jnp.float32)

        def _gate_regularizer_and_stats(self, *args, **kwargs):
            _, stats = super()._gate_regularizer_and_stats(*args, **kwargs)
            return jnp.zeros((), dtype=jnp.float32), stats

    model = FlowBoxModel(
        gene_dim=100, latent_dim=16, condition_dim=16, hidden_dims=(256, 256),
        encoder_hidden=(512, 256), decoder_hidden=(256, 512), time_embed_dim=256,
        gamma=0.5, enable_dissipation=True, use_latent_bottleneck=True, dropout_rate=0.1,
        direction_weight_max=0.80, max_guidance_ratio=0.20, n_tokens=16, token_dim=16,
        num_flow_layers=4, num_potential_layers=3, num_heads=4, num_scales=3,
        cond_dropout_rate=0.05,
    )
    return RevisionTrainer(
        model=model, learning_rate=2e-4, weight_decay=1e-4, ranking_margin=1.0,
        gamma=0.5, warmup_steps=2800, ema_decay=0.995, endpoint_alignment_weight=0.35,
        gate_reg_weight=0.02, rollout_steps_train=2, seed=seed,
    )


def read_data(path):
    import anndata as ad

    a = ad.read_h5ad(path, backed="r")
    try:
        raw = a.obsm["X_aligned"]
        if hasattr(raw, "columns"):
            axes = np.asarray(raw.columns, dtype=str)
        else:
            axes = np.asarray(a.uns.get("aligned_features", [f"aligned_{i}" for i in range(100)]), dtype=str)
        x = raw.toarray() if hasattr(raw, "toarray") else np.asarray(raw)
        x, ids, axes = checked(x.astype(np.float32, copy=False), np.asarray(a.obs_names, dtype=str), axes)
        flags = a.obs["is_control"]
        if flags.isna().any() or not flags.isin([0, 1]).all() or a.obs["condition"].isna().any():
            raise ValueError("Require condition and boolean or binary is_control annotations")
        return x, ids, axes, a.obs["condition"].to_numpy(dtype=str), flags.to_numpy(dtype=bool)
    finally:
        a.file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-seed", type=int, required=True)
    parser.add_argument("--batch", type=int, default=512, help="Prediction batch size")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    c = args.condition
    x, ids, axes, labels, controls = read_data(args.data)
    source, target, sampler, ctrl, pert, vectors = prepare(x, labels, controls, c, args.seed, args.source_seed)
    trainer = make_trainer(args.seed)
    out = args.output / "snapshots" / c
    out.mkdir(parents=True, exist_ok=False)
    (args.output / "truth").mkdir(parents=True, exist_ok=True)
    with (args.output / "truth" / f"{c}.npz").open("xb") as f:
        np.savez_compressed(f, X_aligned=x[target], cell_id=ids[target], condition=c,
                            aligned_features=axes, source_cell_id=ids[source])
    (out / "settings.json").write_text(json.dumps({
        "condition": c, "train_seed": args.seed, "source_seed": args.source_seed,
        "prediction_batch": args.batch, "euler_steps": 100, "iterations": STEPS,
    }, indent=2), encoding="utf-8")
    train_ctrl, train_pert = x[ctrl], x[pert]
    code = embedding(c)
    for step in range(300, 5101, 300):
        folder = out / f"iter{step:06d}"
        trainer.train(train_ctrl, train_pert, vectors, num_iterations=300, batch_size=8,
                      log_freq=50, save_dir=str(folder), condition_sampler=sampler)
        if len(trainer.history["loss_total"]) != step or not (folder / "last_model.pkl").is_file():
            raise RuntimeError(f"Checkpoint missing or incomplete at step {step}")
        if step in STEPS:
            chunks = []
            for i in range(0, len(source), args.batch):
                cells = x[source[i:i + args.batch]]
                cond = np.repeat(code[None, :], len(cells), axis=0)
                chunks.append(trainer.predict(cells, cond, n_steps=100))
            pred, _, _ = checked(np.concatenate(chunks), ids[source], axes)
            with (out / f"iter{step:06d}.npz").open("xb") as f:
                np.savez_compressed(f, X_aligned=pred, source_cell_id=ids[source],
                                    aligned_features=axes, condition=c, iteration=step,
                                    train_seed=args.seed, source_seed=args.source_seed,
                                    guidance_cap=float(trainer._dynamic_guidance_ratio_cap))


if __name__ == "__main__":
    main()
