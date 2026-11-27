"""Generate the forward-only step-0 feature pool, without training a student."""
import argparse
from pathlib import Path
import time

import torch

from data import digest, read, tensor_hash, write
from models import BASE, ImageFeatures, Student


def adapter_hash(state):
    return digest({n: tensor_hash(v) for n, v in sorted(state.items())})


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", default=BASE)
    p.add_argument("--count", type=int, default=24576)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--sigma", type=float, default=1.)
    a = p.parse_args()
    start = time.monotonic()
    bank = read(a.reference)
    student = Student(a.device, base=a.base, seed=a.seed, sigma=a.sigma)
    config = bank["feature_config"]
    encoder = ImageFeatures(a.device, fp32=config["encoder_dtype"] == "fp32")
    if min(a.count, a.batch) < 1:
        p.error("--count and --batch must be positive")
    rng = torch.Generator().manual_seed(a.seed + 2**40)
    ids = torch.randint(len(bank["captions"]), (a.count,), generator=rng)
    noise_seeds = torch.randint(2**62, (a.count,), generator=rng)
    features = []
    for i in range(0, a.count, a.batch):
        idx = ids[i:i + a.batch]
        rgb = student([bank["captions"][j] for j in idx.tolist()], noise_seeds[i:i + len(idx)])
        features.append(encoder(rgb, bank["text"][idx].to(a.device), config["text_weight"]).cpu())
    z = torch.cat(features)
    adapter_id = adapter_hash(student.adapter_state())
    pool_id = digest([bank["artifact_id"], a.base, adapter_id, a.sigma, tensor_hash(ids),
                      tensor_hash(noise_seeds), tensor_hash(z)])
    seconds = time.monotonic() - start
    write(a.out, dict(z=z, ids=ids, noise_seeds=noise_seeds, artifact_id=bank["artifact_id"],
                      pool_id=pool_id, adapter_hash=adapter_id,
                      base=a.base, seed=a.seed, sigma=a.sigma, images_no_grad=len(ids),
                      seconds=seconds, gpu_hours=seconds / 3600 if torch.device(a.device).type == "cuda" else 0.))
    print(a.out)


if __name__ == "__main__":
    main()
