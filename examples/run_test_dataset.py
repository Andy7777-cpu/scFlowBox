"""One real JAX update and a short Euler rollout on a synthetic input."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.verify_test_data import TEST, verify
from scflowbox.metrics import population_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "quickstart")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    checksum = verify()

    import jax
    import jax.numpy as jnp
    from scflowbox.gf0415 import FlowBoxModel, FlowBoxTrainer
    from experiments.revision.train_step import make_multicond_jit_step

    with (TEST / "toy.csv").open(encoding="ascii") as handle:
        rows = list(csv.DictReader(handle))

    def cells(group):
        return jnp.asarray([[float(row[f"x{j}"]) for j in range(8)]
                            for row in rows if row["group"] == group], dtype=jnp.float32)

    x, y = cells("control"), cells("target")
    c = jnp.tile(jnp.array([[1., 0.]], dtype=jnp.float32), (len(x), 1))
    model = FlowBoxModel(gene_dim=8, latent_dim=8, condition_dim=2, token_dim=8,
                         n_tokens=4, num_heads=2, num_flow_layers=4, num_potential_layers=1,
                         encoder_hidden=(32,), decoder_hidden=(32,), time_embed_dim=16,
                         dropout_rate=0., enable_dissipation=True, max_guidance_ratio=0.45)
    trainer = FlowBoxTrainer(model, seed=args.seed, learning_rate=5e-4)
    trainer.init_model(x, c)
    step = make_multicond_jit_step(trainer, use_endpoint=False, use_gate_reg=False)
    pair_key, t_key, step_key = jax.random.split(jax.random.PRNGKey(args.seed + 1), 3)
    t = jax.random.uniform(t_key, (1, len(x)))
    params, _, loss, aux, _ = step(
        trainer._params, trainer._opt_state, x[None], jax.random.permutation(pair_key, y)[None],
        t, c[None], step_key, 1., 1., 1., 1., 0.45,
    )

    @jax.jit
    def velocity(state, time):
        return model.apply({"params": params["model"]}, state, jnp.full((len(x),), time),
                           c, training=False, return_components=True)

    state = x
    for k in range(4):
        v, parts = velocity(state, k / 4)
        np.testing.assert_allclose(v, parts["v_base_gene"] + parts["v_guidance_gene"],
                                   atol=2e-6, rtol=1e-5)
        np.testing.assert_allclose(parts["scale_weights"].sum(-1), 1, atol=2e-6)
        state = state + v * 0.25
    scores = population_scores(y, state)
    report = dict(input_sha256=checksum, synthetic=True, updates=1, euler_steps=4,
                  seed=args.seed, backend=jax.default_backend(), loss=float(loss),
                  flow_loss=float(aux["loss_fm"]), contrastive_loss=float(aux["loss_diss_raw"]),
                  scores=scores)
    text = json.dumps(report, indent=2, allow_nan=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "predicted.npy", np.asarray(state), allow_pickle=False)
    (args.out_dir / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
