"""Create a split-bound, joint-feature Nyström reference from an existing teacher cache."""
import argparse
import json
from pathlib import Path

import torch

from kale_matching.kernel import build_kernel
from kale_matching.models.features import IMAGE_TOWERS, SIGLIP, ImageFeatures, encode_text
from kale_matching.models.sampling import decode_grid, decode_latent
from kale_matching.models.student import BASE

from .artifacts import digest, tensor_hash, write
from .cache import manifest, split_rows, teacher_input


def make_bank(rows, splits, z, text, feature_config, landmarks, seed, device):
    train, dev = splits["train"], splits["dev"]
    train_z = z[train].contiguous()
    fingerprint = digest(dict(features=feature_config, manifest=digest(rows), splits=splits,
                              train_z=tensor_hash(train_z), dev_z=tensor_hash(z[dev]),
                              landmarks=landmarks, seed=seed))
    kernel = build_kernel(train_z.to(device), landmarks, seed)
    return dict(schema=1, artifact_id=fingerprint, feature_config=feature_config, landmark_seed=seed,
                split_hash=digest(splits), manifest_hash=digest(rows), split=splits,
                captions=[rows[i]["caption"] for i in train], text=text[train],
                train_z=train_z, dev_z=z[dev], kernel=kernel)


def external_prompts(paths):
    prompts = []
    for path in paths:
        raw = path.read_text(encoding="utf-8-sig")
        if path.suffix.lower() == ".json":
            data = json.loads(raw)
            if isinstance(data, dict):
                if not all(isinstance(v, list) for v in data.values()):
                    raise ValueError(f"{path} needs category lists or a list of prompts")
                data = [s for group in data.values() for s in group]
            if not isinstance(data, list) or not all(isinstance(s, str) for s in data):
                raise ValueError(f"{path} needs raw prompt strings")
            prompts.extend(data)
            continue
        lines = raw.splitlines()
        for line in filter(str.strip, lines):
            obj = json.loads(line) if line.lstrip().startswith(("{", '"')) else line.strip()
            if isinstance(obj, dict):
                obj = obj.get("prompt", obj.get("caption"))
            if not isinstance(obj, str):
                raise ValueError(f"{path} needs one prompt string per line")
            prompts.append(obj)
    return prompts


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--external-prompts", type=Path, nargs="*", default=[])
    p.add_argument("--holdout", type=int, default=2500)
    p.add_argument("--landmarks", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--text-weight", type=float, default=1.)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--encoder-dtype", choices=["fp32", "bf16"], default="fp32")
    a = p.parse_args()
    rows = manifest(a.manifest)
    captions = [r["caption"] for r in rows]
    external = external_prompts(a.external_prompts)
    splits = split_rows(captions, a.seed, a.holdout, external)
    text = encode_text(captions, a.device)
    enc = ImageFeatures(a.device, fp32=a.encoder_dtype == "fp32")
    vae = None
    z = []
    for start in range(0, len(rows), a.batch):
        batch = [teacher_input(r, a.manifest.parent) for r in rows[start:start + a.batch]]
        if len({kind for kind, _ in batch}) != 1:
            raise ValueError("Use one input layout per manifest, or --batch 1")
        x = torch.stack([v for _, v in batch]).to(a.device)
        kind = batch[0][0]
        if kind != "rgb":
            if vae is None:
                from diffusers import AutoencoderKLFlux2
                vae = AutoencoderKLFlux2.from_pretrained(BASE, subfolder="vae",
                        torch_dtype=torch.bfloat16).to(a.device).eval()
            x = decode_grid(vae, x) if kind == "flux_grid" else decode_latent(vae, x)
        z.append(enc(x, text[start:start + len(x)].to(a.device), a.text_weight).cpu())
    features = dict(encoder_dtype=a.encoder_dtype, image_towers=IMAGE_TOWERS, text_tower=SIGLIP,
                    text_weight=a.text_weight, pooling="fd-primary", joint_version=1)
    bank = make_bank(rows, splits, torch.cat(z), text, features, a.landmarks, a.seed, a.device)
    directory = a.out / bank["artifact_id"]
    write(directory / "reference.pt", bank)
    write(directory / "split.json", dict(manifest_hash=bank["manifest_hash"], split=splits,
          counts={s: len(ids) for s, ids in splits.items()}, external_prompts_checked=len(external)))
    print(directory / "reference.pt")


if __name__ == "__main__":
    main()
