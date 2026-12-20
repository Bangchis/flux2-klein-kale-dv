"""Prepare standalone public pilot data or index an existing private teacher manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from urllib.request import urlretrieve
from zipfile import ZipFile

import torch

from kale_matching.models.student import BASE
from kale_matching.models.transfer import SD35
from kale_matching.eval.images import save_image
from .artifacts import digest, write
from .cache import manifest, prompt_id, split_rows
from .prepare import external_prompts

COCO = "https://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_SHA = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
FD_MODEL = "checkpoints/post-trained/pMF-H_FD-SIM.pth"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def coco(root, count, seed):
    archive = root / "annotations_trainval2017.zip"
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        urlretrieve(COCO, tmp)
        if sha(tmp) != COCO_SHA:
            raise ValueError("Bad COCO download")
        tmp.replace(archive)
    if sha(archive) != COCO_SHA:
        raise ValueError("Bad COCO checksum")
    with ZipFile(archive) as z:
        annotations = json.loads(z.read("annotations/captions_train2017.json"))["annotations"]
    random.Random(seed).shuffle(annotations)
    unique = {}
    for ann in annotations:
        caption = ann["caption"].strip()
        if caption:
            unique.setdefault(prompt_id(caption), caption)
        if len(unique) == count:
            break
    if len(unique) != count:
        raise ValueError("Not enough distinct COCO captions")
    dest = root / "coco.jsonl"
    content = "".join(json.dumps(dict(caption=c)) + "\n" for c in unique.values())
    if dest.exists() and dest.read_text() != content:
        raise FileExistsError("Use a new root for a different caption set")
    dest.write_text(content, encoding="utf-8")


def download(root, domain, model):
    from huggingface_hub import hf_hub_download, snapshot_download
    if domain == "imagenet":
        base = Path(hf_hub_download("jjiaweiyang/FD-Loss", FD_MODEL, local_dir=root))
        write(root / "init.json", dict(source="jjiaweiyang/FD-Loss", sha256=sha(base)))
    else:
        path = snapshot_download(model)
        text = snapshot_download("google/siglip2-so400m-patch16-256")
        write(root / "models.json", dict(base=model, revision=Path(path).name, text_revision=Path(text).name))


@torch.no_grad()
def generate(a):
    prompts = manifest(a.prompts or a.root / "coco.jsonl")
    if not prompts:
        raise ValueError("Empty captions file")
    config = dict(model=a.model, steps=a.steps, guidance=a.guidance, size=512, seed=a.seed,
                  captions=digest([p["caption"] for p in prompts]))
    meta = a.root / "teacher.json"
    if not meta.exists() and ((a.root / "rgb").exists() or (a.root / "teacher.jsonl").exists()):
        raise FileExistsError("Existing teacher files without metadata. Use a fresh root.")
    if meta.exists() and json.loads(meta.read_text()) != config:
        raise ValueError("Different teacher or prompt stream. Use a fresh root.")
    write(meta, config)
    if a.domain == "sd35":
        from diffusers import StableDiffusion3Pipeline as Pipeline
    else:
        from diffusers import Flux2KleinPipeline as Pipeline
    pipe = Pipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16).to("cuda")
    rows = [dict(caption=row["caption"], image=f"rgb/{i:08d}.png", seed=i + a.seed,
                 teacher=digest(config)) for i, row in enumerate(prompts)]
    todo = [r for r in rows if not (a.root / r["image"]).is_file()]
    for i in range(0, len(todo), a.batch):
        batch = todo[i:i + a.batch]
        rng = [torch.Generator(device="cuda").manual_seed(row["seed"]) for row in batch]
        rgb = pipe(prompt=[row["caption"] for row in batch], generator=rng, height=512, width=512,
                   num_inference_steps=a.steps, guidance_scale=a.guidance, output_type="pt").images
        for row, x in zip(batch, rgb, strict=True):
            save_image(a.root / row["image"], x)
    temp = a.root / "teacher.jsonl.tmp"
    temp.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    temp.replace(a.root / "teacher.jsonl")


def split(a):
    # Lightweight metadata for panel evaluation. No extra 24k FLUX forwards on SD3.5.
    path = a.manifest or a.root / "teacher.jsonl"
    rows = manifest(path)
    if (a.root / "teacher.json").is_file() and path.resolve() == (a.root / "teacher.jsonl").resolve():
        teacher = json.loads((a.root / "teacher.json").read_text())
        if teacher["model"] != a.model or any(r.get("teacher") != digest(teacher) for r in rows):
            raise ValueError("Teacher model or manifest does not match generation metadata")
    if a.domain == "sd35" and any("image" not in r and r.get("layout") not in ("rgb01", "rgb_uint8") for r in rows):
        raise ValueError("SD3.5 must use RGB endpoints")
    captions = [r["caption"] for r in rows]
    partitions = split_rows(captions, a.seed, a.holdout, external_prompts(a.external_prompts))
    key = digest([a.domain, rows, partitions])
    data = dict(split=partitions, manifest_hash=digest(rows), artifact_id=key)
    meta = a.root / "split.json"
    if meta.exists() and data != json.loads(meta.read_text()):
        raise ValueError("Existing split differs. Use a fresh root.")
    write(meta, data)
    write(a.root / "eval_reference.pt", dict(**data, captions=[captions[i] for i in partitions["train"]]))
    write(a.root / "eval_pool.pt", dict(artifact_id=key, pool_id=key, panel_only=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["download", "coco", "generate", "split"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--domain", choices=["flux", "sd35", "imagenet"], default="flux")
    p.add_argument("--count", type=int, default=100000)
    p.add_argument("--holdout", type=int, default=2500)
    p.add_argument("--external-prompts", type=Path, nargs="*", default=[])
    p.add_argument("--model")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--guidance", type=float)
    p.add_argument("--prompts", type=Path)
    p.add_argument("--manifest", type=Path)
    a = p.parse_args()
    if a.domain == "imagenet" and a.action != "download":
        p.error("Use kale_matching.data.imagenet for real images")
    if min(a.count, a.batch, a.steps, a.holdout) < 1:
        p.error("Counts must be positive")
    a.root.mkdir(parents=True, exist_ok=True)
    a.model = a.model or (SD35 if a.domain == "sd35" else BASE)
    if a.guidance is None:
        a.guidance = 4.5 if a.domain == "sd35" else 4.
    if a.action == "download":
        download(a.root, a.domain, a.model)
    elif a.action == "coco":
        coco(a.root, a.count, a.seed)
    elif a.action == "generate":
        generate(a)
    else:
        split(a)


if __name__ == "__main__":
    main()
