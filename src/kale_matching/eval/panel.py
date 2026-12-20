"""Evaluate one checkpoint on a shared set of prompts and noise seeds."""
import json

import torch

from kale_matching.data.artifacts import digest, read, write
from kale_matching.data.cache import manifest, prompt_id

from .images import Images, save_image
from .metrics import dino_embedder, paired_report, scores, summarize
from .prompts import evaluate_prompts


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
               artifact_id=bank["artifact_id"], manifest_hash=bank["manifest_hash"],
               split_hash=digest(list(idx)), n_eval=len(idx),
               gradient_images=model.grad_images, bootstrap_draws=a.bootstrap,
               scores={}, paired_differences={},
               teacher_floor=dict(n_per_side=split_at, fd_dinov2=floor[0].item(), kid_dinov2=floor[1].item()))
    prompt_details = None
    if a.geneval or a.hpd or a.diversity:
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
