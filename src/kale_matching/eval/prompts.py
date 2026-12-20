"""GenEval, HPDv2 preference scores and across-seed diversity."""
import json
from pathlib import Path
import random
import subprocess
import sys

import torch
from torch.nn import functional as F

from kale_matching.data.artifacts import digest, write
from kale_matching.data.cache import prompt_id

from .images import save_image
from .metrics import dino_embedder, summarize


def hpd_split(groups, split, seed):
    result = []
    rng = random.Random(seed)
    seen = set()
    if len(groups) != 4:
        raise ValueError("Supply four HPDv2 prompt categories")
    for group, prompts in sorted(groups.items()):
        unique = sorted({s for s in prompts if prompt_id(s) not in seen})
        if len({prompt_id(s) for s in unique}) != len(unique):
            raise ValueError("Duplicate normalized prompts inside an HPDv2 category")
        if len(unique) < 200:
            raise ValueError(f"{group} needs 200 distinct prompts for val/test")
        rng.shuffle(unique)
        seen.update(prompt_id(s) for s in unique[:200])
        start = 0 if split == "val" else 100
        result.extend((group, s) for s in unique[start:start + 100])
    return result


def render(model, caption, paths, seeds, batch):
    missing = [(p, seed) for p, seed in zip(paths, seeds) if not p.exists()]
    for i in range(0, len(missing), batch):
        chunk = missing[i:i + batch]
        rgb = model.generate([caption] * len(chunk), [s for _, s in chunk])
        for (p, _), x in zip(chunk, rgb):
            save_image(p, x)


def add_score(values, metric, group, prompt, score):
    by_prompt = values.setdefault(metric, {}).setdefault(group, {})
    by_prompt.setdefault(prompt_id(prompt), []).append(float(score))


def pil_rgb(path):
    from PIL import Image
    with Image.open(path) as img:
        return img.convert("RGB")


def preference(images, values, device):
    import hpsv2
    for group, caption, path in images:
        s = hpsv2.score(str(path), caption, hps_version="v2.1")
        add_score(values, "hpsv2.1", group, caption, s[0])
    import ImageReward as RM
    model = RM.load("ImageReward-v1.0", device=device)
    for group, caption, path in images:
        add_score(values, "image_reward", group, caption, model.score(caption, str(path)))
    del model
    from transformers import AutoModel, AutoProcessor
    processor = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").eval().to(device)
    for group, caption, path in images:
        tokens = processor(text=[caption], padding=True, truncation=True, max_length=77, return_tensors="pt")
        pixels = processor(images=pil_rgb(path), return_tensors="pt")
        t = model.get_text_features(**tokens.to(device))
        x = model.get_image_features(**pixels.to(device))
        t = getattr(t, "pooler_output", t)
        x = getattr(x, "pooler_output", x)
        s = model.logit_scale.exp() * F.cosine_similarity(t, x)
        add_score(values, "pickscore", group, caption, s.item())


@torch.no_grad()
def evaluate_prompts(a, model, bank, subset, dest):
    external_hashes = [digest(p.read_text(encoding="utf-8"))
                       for p in (a.geneval, a.hpd) if p is not None]
    root = dest / ("prompts-" + digest([external_hashes, a.diversity, a.split])[:16])
    root.mkdir(parents=True, exist_ok=True)
    train_keys = {prompt_id(s) for s in bank["captions"]}
    def check(s):
        if prompt_id(s) in train_keys:
            raise ValueError("External evaluation prompt appears in training reference")
    values = {}
    if a.geneval is not None:
        if a.detector is None or a.geneval_root is None:
            raise ValueError("GenEval needs --detector and --geneval-root")
        source = [json.loads(s) for s in a.geneval.read_text(encoding="utf-8").splitlines() if s.strip()]
        folder = root / "geneval"
        count = 4 if a.split == "test" else 1
        for i, row in enumerate(source):
            prompt = row["prompt"]
            check(prompt)
            sub = folder / f"{i:05d}"
            sub.mkdir(parents=True, exist_ok=True)
            write(sub / "metadata.jsonl", row)
            render(model, prompt, [sub / "samples" / f"{j:05d}.png" for j in range(count)],
                   [a.seed + 4 * i + j for j in range(count)], a.batch)
        output = (root / "detector.jsonl").resolve()
        with model.offload():
            subprocess.run([a.detector_python, "evaluation/evaluate_images.py", str(folder.resolve()),
                            "--outfile", str(output), "--model-path", str(a.detector.resolve())],
                           cwd=a.geneval_root, check=True)
        results = [json.loads(s) for s in output.read_text(encoding="utf-8").splitlines()]
        expected = {(r["tag"], r["prompt"]): count for r in source}
        for row in results:
            key = (row["tag"], row["prompt"])
            if key not in expected:
                raise ValueError("Unexpected GenEval output prompt")
            expected[key] -= 1
            add_score(values, "geneval", row["tag"], row["prompt"], row["correct"])
        if any(expected.values()):
            raise ValueError("Incomplete GenEval scoring")
    if a.hpd is not None:
        images = []
        groups = json.loads(a.hpd.read_text(encoding="utf-8"))
        for i, (group, caption) in enumerate(hpd_split(groups, a.split, a.seed)):
            check(caption)
            path = root / "hpd" / f"{i:04d}.png"
            render(model, caption, [path], [a.seed + i], a.batch)
            images.append((group, caption, str(path.resolve())))
        request = root / "preference-input.json"
        result = root / "preference.json"
        write(request, images)
        with model.offload():
            subprocess.run(
                [a.reward_python, "-m", "kale_matching.eval.prompts", str(request.resolve()),
                 str(result.resolve()), a.device],
                cwd=Path(__file__).resolve().parents[2], check=True,
            )
        values.update(json.loads(result.read_text(encoding="utf-8")))
    if a.diversity:
        import numpy as np
        prompts = list({prompt_id(r["caption"]): r["caption"] for r in subset}.values())
        chosen = random.Random(a.seed).sample(prompts, 50)
        embed = dino_embedder(a.device)
        for i, caption in enumerate(chosen):
            paths = [root / "diversity" / f"{i:03d}-{j}.png" for j in range(8)]
            render(model, caption, paths, [a.seed + 8 * i + j for j in range(8)], a.batch)
            image = torch.stack([torch.from_numpy(np.array(pil_rgb(p))).permute(2, 0, 1) for p in paths])
            z = F.normalize(torch.cat([embed(t.to(a.device).float() / 255) for t in image.split(a.batch)]), dim=1)
            pairs = torch.triu_indices(8, 8, offset=1)
            distance = (1 - (z @ z.T)[pairs[0], pairs[1]]).mean()
            add_score(values, "diversity", "all", caption, distance)
    details = dict(panel_signature=digest([bank["artifact_id"], external_hashes, a.seed, a.split, a.diversity]),
                   observations=values)
    write(root / "observations.json", details)
    out = {m: summarize(g, a.bootstrap, a.seed) for m, g in values.items()}
    if "diversity" in out:
        out["diversity"].update(n_images=400, n_pairs_per_prompt=28)
    return out, details


if __name__ == "__main__":
    request, out, device = sys.argv[1:]
    values = {}
    with torch.no_grad():
        preference(json.loads(Path(request).read_text(encoding="utf-8")), values, device)
    write(out, values)
