"""Train the fixed-lambda KALE-Matching arm or its same-buffer MMD control."""
import torch.distributed as dist

from .config import parse_args
from .loop import run


def main():
    args = parse_args()
    try:
        run(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
