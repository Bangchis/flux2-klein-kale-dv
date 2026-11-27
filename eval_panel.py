"""Score a one-step checkpoint or reference on held-out, prompt-paired DINOv2 features."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from data import digest, manifest, prompt_id, read, teacher_input, write
from models import BASE, Student, decode_grid, decode_latent
from pool import adapter_hash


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


def save_image(path, x):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (x.detach().float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    temp = path.with_suffix(".tmp")
    Image.fromarray(arr).save(temp, format="PNG")
    temp.replace(path)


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


class Images:
    def __init__(self, label, pool, device):
        self.label = label
        self.device = device
        self.student = self.teacher = self.vae = None
        self.hours, self.grad_images = 0., 0
        self.identity = label
        if label == "four-step":
            from diffusers import Flux2KleinPipeline
            self.teacher = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B",
                           torch_dtype=torch.bfloat16).to(device)
        elif label != "teacher25":
            state = None if label == "initial" else read(label)
            if state is not None:
                if state["config"]["artifact_id"] != pool["artifact_id"] or state["config"]["pool_id"] != pool["pool_id"]:
                    raise ValueError("Checkpoint and reference/pool provenance mismatch")
                self.hours = state["gpu_hours"]
                self.grad_images = state["images_with_grad"]
            self.student = Student(device, base=pool["base"], seed=pool["seed"], sigma=pool["sigma"])
            if state:
                self.student.load_adapter(state["adapter"])
            self.student.net.eval()
            self.identity = adapter_hash(self.student.adapter_state())

    @contextmanager
    def offload(self):
        modules = [self.student.pipe if self.student else None, self.teacher, self.vae]
        on_gpu = [m for m in modules if m is not None and torch.device(self.device).type == "cuda"]
        for m in on_gpu:
            m.to("cpu")
        if on_gpu:
            torch.cuda.empty_cache()
        try:
            yield
        finally:
            for m in on_gpu:
                m.to(self.device)

    def reference(self, rows, root):
        features = []
        for row in rows:
            kind, data = teacher_input(row, root)
            if kind != "rgb":
                if self.vae is None:
                    from diffusers import AutoencoderKLFlux2
                    self.vae = AutoencoderKLFlux2.from_pretrained(BASE, subfolder="vae",
                               torch_dtype=torch.bfloat16).to(self.device).eval()
                decode = decode_grid if kind == "flux_grid" else decode_latent
                data = decode(self.vae, data[None].to(self.device))[0]
            features.append(data.to(self.device))
        return torch.stack(features)

    def generate(self, captions, seeds):
        if self.student is not None:
            return self.student(captions, seeds)
        if self.teacher is None:
            from diffusers import Flux2KleinPipeline
            self.teacher = Flux2KleinPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16).to(self.device)
        four = self.label == "four-step"
        rng = [torch.Generator(device=self.device).manual_seed(int(s)) for s in seeds]
        return self.teacher(prompt=captions, height=512, width=512, generator=rng,
                            num_inference_steps=4 if four else 25, guidance_scale=1. if four else 4.,
                            output_type="pt").images


@torch.no_grad()
def evaluate(a):
    bank, pool = read(a.reference), read(a.pool)
    rows = manifest(a.manifest)
    if digest(rows) != bank["manifest_hash"] or bank["artifact_id"] != pool["artifact_id"]:
        raise ValueError("Manifest, reference and pool must match")
    model = Images(a.checkpoint, pool, a.device)
    idx = bank["split"][a.split]
    subset = [rows[i] for i in idx]
    ids = [prompt_id(r["caption"]) for r in subset]
    key = digest([bank["artifact_id"], pool["pool_id"], model.identity, a.split, a.seed])
    dest = a.out / key
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "dinov2.pt"
    if path.exists():
        data = read(path)
        x, y = data["generated"], data["teacher"]
    else:
        embed = dino_embedder(a.device)
        x, y = [], []
        for i in range(0, len(idx), a.batch):
            batch = subset[i:i + a.batch]
            reference_rgb = model.reference(batch, a.manifest.parent)
            teacher_feats = embed(reference_rgb)
            y.append(teacher_feats)
            if a.checkpoint == "teacher25":
                rgb = reference_rgb
                x.append(teacher_feats)
            else:
                rgb = model.generate([r["caption"] for r in batch], [a.seed + j for j in idx[i:i + len(batch)]])
                x.append(embed(rgb))
            for j, image in zip(idx[i:i + len(batch)], rgb):
                save_image(dest / "images" / f"{j:08d}.png", image)
        x, y = torch.cat(x), torch.cat(y)
        write(path, dict(generated=x, teacher=y, ids=ids, indices=idx,
                         artifact_id=bank["artifact_id"], seed=a.seed, split=a.split))
        del embed
    x, y = x.to(a.device), y.to(a.device)
    split_at = len(y) // 2
    floor = scores(y[:split_at], y[-split_at:])
    out = dict(checkpoint=a.checkpoint, split=a.split, seed=a.seed, gpu_hours=model.hours,
               gradient_images=model.grad_images, bootstrap_draws=a.bootstrap,
               scores={}, paired_differences={},
               teacher_floor=dict(n_per_side=split_at, fd_dinov2=floor[0].item(), kid_dinov2=floor[1].item()))
    prompt_details = None
    if a.geneval or a.hpd or a.diversity:
        from prompt_panel import evaluate_prompts, summarize
        prompt_scores, prompt_details = evaluate_prompts(a, model, bank, subset, dest)
        out["scores"].update(prompt_scores)
        out["prompt_details"] = prompt_details
    if a.checkpoint == "teacher25":
        out["role"] = "reference"
    else:
        out["scores"].update(paired_report(x, y, ids, a.bootstrap, a.seed))
        for other in a.compare:
            saved = read(other)
            if (saved["artifact_id"], saved["indices"], saved["seed"]) != (bank["artifact_id"], idx, a.seed):
                raise ValueError("Cannot pair different prompts, generation seeds or feature artifacts")
            diffs = paired_report(x, y, ids, a.bootstrap, a.seed, saved["generated"].to(a.device))
            if prompt_details:
                other_report = json.loads(other.with_name("metrics.json").read_text(encoding="utf-8"))
                d = other_report.get("prompt_details", {})
                if d.get("panel_signature") != prompt_details["panel_signature"]:
                    raise ValueError("Use the same external prompt sets, split and seeds for both rows")
                for name, obs in prompt_details["observations"].items():
                    diffs[name] = summarize(obs, a.bootstrap, a.seed, d["observations"][name])
            for metric in diffs.values():
                ci = metric["ci95"]
                metric["separation"] = None if ci is None else (
                    "not separated" if ci[0] <= 0 <= ci[1] else "separated")
            out["paired_differences"][str(other)] = diffs
    write(dest / "metrics.json", out)
    print(dest / "metrics.json")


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
