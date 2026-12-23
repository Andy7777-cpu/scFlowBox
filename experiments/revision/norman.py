"""Run the available Norman2019 variants on prepared, held-out perturbation splits."""

import argparse
import json
from pathlib import Path

# The paper adds V7 and V8 to the seven archived configurations.
RECIPES = {
    "V1": "FM_only",
    "V2": "FM_End",
    "V3": "Pot_woEnd",
    "V4": "Full_R2",
    "V5": "Full_R4",
    "V6": "Full_woGateReg",
    "V9": "Pot_woGateReg",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory of prepared H5AD split files")
    parser.add_argument("--output-dir", type=Path, help="Parent of new per-run folders, required for training")
    parser.add_argument("--split", type=int, default=0, choices=range(5))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--variants", choices=RECIPES, nargs="+", default=["V9"])
    parser.add_argument("--steps", type=int, default=4000, help="Total optimizer updates and schedule length")
    parser.add_argument("--bench-steps", type=int, default=0, help="Optional synchronized updates after training")
    parser.add_argument("--save-predictions", action="store_true", help="Save predicted cell states in PCA space")
    parser.add_argument("--check-data", action="store_true", help="Validate the split without training or writing")
    args = parser.parse_args(argv)
    if not args.check_data and args.output_dir is None:
        parser.error("--output-dir is required for training")
    if args.steps < 1 or args.bench_steps < 0 or not all(0 <= s < 2**32 for s in args.seeds):
        parser.error("Use positive --steps, nonnegative --bench-steps, and unsigned 32-bit seeds")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.variants)) != len(args.variants):
        parser.error("Seeds and variants must be unique")
    return args


def main(argv=None):
    args = parse_args(argv)
    from norman_data import read_split

    train, test, tasks = read_split(args.data_dir, args.split)
    print(f"Split {args.split}: {train.n_obs} training and {test.n_obs} test cells, "
          f"{train.n_vars} genes, {train.obsm['X_pca'].shape[1]} PCs.")
    print(f"Held-out conditions: { {k: len(v) for k, v in tasks.items()} }")
    if args.check_data:
        return

    from norman_data import prepare_context, make_evaluator
    from norman_training import train_variant

    ctx = prepare_context(train, test, tasks)
    for variant in args.variants:
        for seed in args.seeds:
            out = args.output_dir / f"split{args.split}_{variant}_seed{seed}"
            out.mkdir(parents=True, exist_ok=False)
            evaluate = make_evaluator(ctx, args.split, out, args.save_predictions)
            rows, timing = train_variant(
                ctx["train_index"], ctx["cond_dim"], RECIPES[variant],
                schedule_steps=args.steps, seed=seed, eval_at=(args.steps,),
                evaluate=evaluate, bench_steps=args.bench_steps,
            )
            for metric, frame in rows[args.steps].items():
                frame.assign(variant=variant, seed=seed).to_csv(out / f"{metric}.csv", index=False)
            timing.update(split=args.split, paper_variant=variant)
            (out / "timing.json").write_text(json.dumps(timing, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
