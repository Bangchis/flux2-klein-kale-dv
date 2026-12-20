"""Image-marginal Fréchet baseline. Raw moments use an image-count calibrated EMA."""
import argparse
import math
from pathlib import Path

import torch

from kale_matching.data.artifacts import digest, read, tensor_hash, write
from kale_matching.data.panel_reference import image_rows, load_shards, shard_positions
from .step import gather


def moments(x):
    x = x.double()
    return x.mean(0), x.T @ x / len(x)


def covariance(pair, ridge):
    mean, second = pair
    cov = second - torch.outer(mean, mean)
    return (cov + cov.T) * .5 + torch.eye(len(mean), device=mean.device, dtype=mean.dtype) * ridge


def reference(pair, ridge):
    cov = covariance(pair, ridge)
    vals, vec = torch.linalg.eigh(cov)
    return pair[0], cov.trace(), (vec * vals.clamp_min(0).sqrt()) @ vec.T


def frechet(pair, target, ridge):
    mean, trace, root = target
    cov = covariance(pair, ridge)
    cross = root @ cov @ root
    vals = torch.linalg.eigvalsh((cross + cross.T) / 2)
    return ((pair[0] - mean).square().sum() + cov.trace() + trace
            - 2 * vals.clamp_min(1e-24).sqrt().sum()).clamp_min(0)


def identity(pool):
    return digest([tensor_hash(pool["rows"]), pool["captions"],
                   tensor_hash(pool["tau"]) if pool["tau"].numel() else None])


def precompute(panel, shards, names, out):
    pool = read(panel / "pool.pt")
    blocks = load_shards(shards)
    pos = shard_positions(blocks, pool["rows"])
    stats = {}
    for name in names:
        rows = image_rows(blocks, pos, name)
        # Accumulate on CPU in blocks instead of materializing all rows in fp64.
        total = torch.zeros(rows.shape[1], dtype=torch.float64)
        gram = torch.zeros(len(total), len(total), dtype=torch.float64)
        for x in rows.split(4096):
            x = x.double()
            total += x.sum(0)
            gram.addmm_(x.T, x)
        stats[name] = (total / len(rows), gram / len(rows))
    write(out, dict(stats=stats, pool_hash=identity(pool), count=len(pos),
                    panel=str(panel.resolve())))


class FD:
    def __init__(self, path, pool, names, device, decay, ridge):
        data = read(path)
        if data["pool_hash"] != identity(pool):
            raise ValueError("FD train rows differ from panel")
        if not 0 <= decay < 1 or not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("FD requires 0 <= decay < 1 and positive ridge")
        self.decay, self.ridge = decay, ridge
        self.refs = {n: reference(tuple(t.to(device) for t in data["stats"][n]), ridge) for n in names}
        self.state = {}
        self.pending = {}

    @torch.no_grad()
    def prefill(self, encode, ids, seeds, micro, world):
        rows = [encode(c) for c in zip(ids.split(micro), seeds.split(micro))]
        for name in self.refs:
            self.state[name] = moments(gather(torch.cat([z[name] for z in rows]).float(), world))

    def loss(self, feats):
        from rdm.compare.grad_balance import self_normalize
        raw = {}
        for name, ref in self.refs.items():
            new = moments(feats[name])
            if name in self.state:
                new = tuple(torch.lerp(now, old, self.decay) for old, now in zip(self.state[name], new))
            self.pending[name] = tuple(x.detach() for x in new)
            raw[name] = frechet(new, ref, self.ridge)
        return sum(self_normalize(v) for v in raw.values()), {n: v.detach().item() for n, v in raw.items()}

    def commit(self, skipped):
        if not skipped:
            self.state = self.pending
        self.pending = {}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--shards", type=Path, required=True)
    p.add_argument("--encoders", nargs="+", default=["inception", "mae", "siglip2"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    precompute(a.panel, a.shards, a.encoders, a.out)
