"""Balanced ImageNet-256 subset pilot, with deterministic class and row IDs."""
import argparse
from pathlib import Path
import random

import torch

from kale_matching.models.features import irdm_battery
from .artifacts import digest, write


def choose(samples, per_class, seed, classes=1000):
    groups = [[] for _ in range(classes)]
    for i, (_, label) in enumerate(samples):
        groups[label].append(i)
    if per_class < 1 or min(map(len, groups)) < per_class:
        raise ValueError("Each class must have at least --per-class images")
    rng = random.Random(seed)
    return [i for group in groups for i in rng.sample(group, per_class)]


@torch.no_grad()
def main():
    from torchvision.datasets import ImageFolder
    from torchvision import transforms as T
    from rdm.compare.median_heuristic import median_bandwidth
    from rdm.compare.reference_math import build_nystrom_reference
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--per-class", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--encoders", nargs="+", default=["inception", "mae", "siglip2"])
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--landmarks", type=int, default=4096)
    p.add_argument("--sigma-scale", type=float, default=1.)
    a = p.parse_args()
    panel = a.root / "panel"
    if panel.exists() or (a.root / "shards").exists():
        raise FileExistsError("Use a new ImageNet root for a new panel")
    ds = ImageFolder(a.train, transform=T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
                                                  T.CenterCrop(256), T.ToTensor()]))
    if len(ds.classes) != 1000:
        p.error("Expected ImageFolder train/ with 1000 sorted synset folders")
    ids = choose(ds.samples, a.per_class, a.seed)
    if not 0 < a.landmarks <= len(ids) or a.sigma_scale <= 0:
        p.error("Invalid landmarks or bandwidth")
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, ids), batch_size=a.batch,
                                          num_workers=4, shuffle=False, pin_memory=True)
    battery = irdm_battery("cuda", bf16=True, names=a.encoders)
    names = battery.names
    parts = {n: [] for n in names}
    for rgb, _ in loader:
        for name, x in battery(rgb.cuda()).items():
            parts[name].append(x.float().cpu())
    del battery
    rows = torch.arange(len(ids))
    image = {n: torch.cat(parts.pop(n)) for n in names}
    labels = [ds.samples[i][1] for i in ids]
    source = [str(Path(ds.samples[i][0]).relative_to(a.train)) for i in ids]
    write(a.root / "selected.json", dict(paths=source, classes=ds.classes))
    write(a.root / "shards/shard_00of01.pt", dict(image=image, indices=rows, encoders=names))
    write(panel / "pool.pt", dict(captions=labels, tau=torch.empty(len(ids), 0), rows=rows))
    for n, x in image.items():
        torch.manual_seed(a.seed)
        sigma = median_bandwidth(x, max_subsample=4096, scale=a.sigma_scale)
        bundle = build_nystrom_reference(x, sigma, n_landmarks=a.landmarks, seed=a.seed)
        bundle.update(beta=0.)
        write(panel / f"{n}_joint_M{a.landmarks}.pt", bundle)
    write(panel / "panel.json", dict(train_rows=len(ids), encoders=names, rows_hash=digest(source),
          config=dict(landmarks=a.landmarks, sigma_scale=a.sigma_scale, per_class=a.per_class, seed=a.seed)))


if __name__ == "__main__":
    main()
