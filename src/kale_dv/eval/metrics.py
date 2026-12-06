"""DINOv2 features, distribution metrics and prompt-paired confidence intervals."""
import torch
from torch.nn import functional as F


def dino_embedder(device):
    import timm
    dino = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                             num_classes=0, dynamic_img_size=True).eval().to(device)
    def embed(rgb):
        # Match the quantized RGB passed to external scorers.
        x = (rgb.float().clamp(0, 1) * 255).round() / 255
        x = F.interpolate(x, (224, 224), mode="bicubic", antialias=True, align_corners=False)
        mean = x.new_tensor(dino.pretrained_cfg["mean"]).view(1, 3, 1, 1)
        std = x.new_tensor(dino.pretrained_cfg["std"]).view(1, 3, 1, 1)
        return dino((x - mean) / std).float().cpu()
    return embed


def scores(x, y):
    if len(x) < 2 or len(y) < 2:
        raise ValueError("Distribution metrics require two or more images per side")
    x, y = x.double(), y.double()
    mx, my = x.mean(0), y.mean(0)
    cx = (x - mx).T @ (x - mx) / (len(x) - 1)
    cy = (y - my).T @ (y - my) / (len(y) - 1)
    ev, v = torch.linalg.eigh(cy)
    root = (v * ev.clamp_min(0).sqrt()) @ v.T
    prod = root @ cx @ root
    cross = torch.linalg.eigvalsh((prod + prod.T) * .5).clamp_min(0).sqrt().sum()
    fd = (mx - my).square().sum() + cx.trace() + cy.trace() - 2 * cross
    def k(a, b):
        return (a @ b.T / a.shape[1] + 1).pow(3)
    def off_diagonal(a):
        gram = k(a, a)
        return (gram.sum() - gram.trace()) / (len(a) * (len(a) - 1))
    return torch.stack([fd.clamp_min(0), off_diagonal(x) + off_diagonal(y) - 2 * k(x, y).mean()])


def paired_report(x, y, ids, repetitions, seed, baseline=None):
    point = scores(x, y)
    if baseline is not None:
        point -= scores(baseline, y)
    groups = {}
    for i, s in enumerate(ids):
        groups.setdefault(s, []).append(i)
    rows = list(groups.values())
    rng = torch.Generator().manual_seed(seed)
    samples = []
    while len(samples) < repetitions:
        selected = torch.randint(len(rows), (len(rows),), generator=rng).tolist()
        idx = [j for i in selected for j in rows[i]]
        val = scores(x[idx], y[idx])
        if baseline is not None:
            val -= scores(baseline[idx], y[idx])
        samples.append(val)
    interval = None
    if samples:
        interval = torch.quantile(torch.stack(samples), point.new_tensor([.025, .975]), dim=0).T.tolist()
    return {name: dict(value=value, n_images=len(x), n_prompts=len(rows),
                       ci95=None if interval is None else interval[j])
            for j, (name, value) in enumerate(zip(("fd_dinov2", "kid_dinov2"), point.tolist()))}


def summarize(values, repetitions, seed, baseline=None):
    """Within-task prompt bootstrap. Seeds of the same prompt form one observation."""
    groups = {}
    total = 0
    for group, prompts in sorted(values.items()):
        scores = []
        for key, raw in sorted(prompts.items()):
            v = torch.as_tensor(raw, dtype=torch.float64)
            total += v.numel()
            if baseline is not None:
                ref = torch.as_tensor(baseline[group][key], dtype=v.dtype)
                if ref.shape != v.shape:
                    raise ValueError("Unpaired metric observations")
                v = v - ref
            scores.append(v.mean())
        groups[group] = torch.stack(scores)
    point = torch.stack([v.mean() for v in groups.values()]).mean().item()
    rng = torch.Generator().manual_seed(seed)
    interval = None
    if repetitions:
        reps = torch.zeros(repetitions, dtype=torch.float64)
        for v in groups.values():
            for start in range(0, repetitions, 256):
                n = min(256, repetitions - start)
                idx = torch.randint(len(v), (n, len(v)), generator=rng)
                reps[start:start+n] += v[idx].mean(1) / len(groups)
        interval = reps.quantile(torch.tensor([.025, .975], dtype=reps.dtype)).tolist()
    return dict(value=point, n_prompts=sum(map(len, groups.values())), n_observations=total, ci95=interval)
