"""Score a checkpoint or reference on a held-out validation or test split."""
import argparse
from pathlib import Path
import sys

from .panel import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--checkpoint", required=True, help="step-*.pt, initial, four-step or teacher25")
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare", type=Path, nargs="*", default=[], help="Other eval rows' dinov2.pt files")
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--geneval", type=Path, help="Official GenEval JSONL for test, separate dev JSONL for val")
    p.add_argument("--geneval-root", type=Path, help="Checkout of djghosh13/geneval")
    p.add_argument("--detector", type=Path, help="Directory of the official GenEval detector weights")
    p.add_argument("--detector-python", default=sys.executable)
    p.add_argument("--hpd", type=Path, help="JSON object mapping the four HPDv2 categories to prompt lists")
    p.add_argument("--reward-python", default=sys.executable)
    p.add_argument("--diversity", action="store_true")
    a = p.parse_args()
    if a.bootstrap < 0 or a.batch < 1:
        p.error("Use a nonnegative bootstrap count and positive batch")
    evaluate(a)


if __name__ == "__main__":
    main()
