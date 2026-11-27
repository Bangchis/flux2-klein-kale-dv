"""Train the fixed-lambda KALE-DV arm or its same-buffer MMD control."""
import argparse
from pathlib import Path

import torch.distributed as dist

from .loop import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=["kale", "mmd"], default="kale")
    p.add_argument("--reference-mode", choices=["global", "matched"], default="global")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=64, help="Global batch across all GPUs")
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--steps", type=int, default=1984)
    p.add_argument("--max-iter", type=int, default=80)
    p.add_argument("--lr", type=float, default=2.83e-6)
    p.add_argument("--clip", type=float, default=1.)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    try:
        run(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
