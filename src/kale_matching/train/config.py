"""Training flags and the experiment settings shared by both arms."""
import argparse
import json
from pathlib import Path

from kale_matching.data.artifacts import digest, read


def parse_args():
    parser = argparse.ArgumentParser(description='Train the one-step KALE-Matching or MMD student.')
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=["kale", "mmd"], default="kale")
    parser.add_argument("--target-ess", type=float,
                        help="KALE only: set lambda from the previous witness to target this ESS fraction")
    parser.add_argument("--reference-mode", choices=["global", "matched"], default="global")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=64, help="Global batch across all GPUs")
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1984)
    parser.add_argument("--max-iter", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2.83e-6)
    parser.add_argument("--clip", type=float, default=1.)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tensorboard", type=Path, help="Also log metrics as TensorBoard scalars here")
    return parser.parse_args()


def choose(study, arm):
    selected = study["selected"]
    if arm == "mmd":
        return next(row for row in study["rows"]
                    if row["capacity"] == selected["capacity"]
                    and row["arm"] == "mmd" and "error" not in row)
    return selected


def load_experiment(args, world):
    if args.batch % world or args.batch < world or min(args.microbatch, args.steps, args.batch) < 1:
        raise ValueError("Positive batch must divide evenly across ranks")

    bank, pool = read(args.reference), read(args.pool)
    study = json.loads(args.study.read_text(encoding="utf-8"))
    if bank["artifact_id"] != study["artifact_id"] or bank["artifact_id"] != pool["artifact_id"]:
        raise ValueError("Study or pool belongs to a different reference")
    if study["pool_id"] != pool["pool_id"]:
        raise ValueError("Study belongs to a different step-0 pool")

    selected = choose(study, args.arm)
    if args.reference_mode == "matched" and selected["arm"] != "mmd":
        raise ValueError("Prompt-matched references require the MMD arm")
    if args.target_ess is not None and (selected["arm"] != "kale" or not 0 < args.target_ess < 1):
        raise ValueError("--target-ess needs the KALE arm and a value in (0, 1)")
    config = {
        "arm": selected["arm"], "lambda": selected["lambda"], "capacity": selected["capacity"],
        "batch": args.batch, "microbatch": args.microbatch, "steps": args.steps, "world": world,
        "lr": args.lr, "clip": args.clip, "max_iter": args.max_iter, "seed": args.seed,
        "reference_mode": args.reference_mode, **({} if args.target_ess is None else
                                                   {"target_ess": args.target_ess}), "artifact_id": bank["artifact_id"],
        "pool_id": pool["pool_id"], "split_hash": bank["split_hash"], "study_hash": digest(study),
        "base": pool["base"], "sigma": pool["sigma"], "initial_adapter_hash": pool["adapter_hash"],
    }
    return bank, pool, selected, config
