"""Encode one shard of the teacher cache for the paper iRDM reference: raw features of the official 10-encoder
training battery (rdm `Battery`, as `rdm.refprep.extract_features`) and the L2-normalized SigLIP2 text tau(c)."""
import argparse
from pathlib import Path

import torch

from kale_matching.models.features import SIGLIP, irdm_battery, irdm_text
from kale_matching.models.sampling import decode_grid, decode_latent
from kale_matching.models.student import BASE

from .artifacts import write
from .cache import manifest, teacher_input


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    path = a.out / f"shard_{a.rank:02d}of{a.world:02d}.pt"
    if path.exists():
        print("exists", path); return
    rows = manifest(a.manifest)
    ids = [i for i in range(len(rows)) if i % a.world == a.rank][:a.limit or None]
    text = irdm_text([rows[i]["caption"] for i in ids], a.device)
    from diffusers import AutoencoderKLFlux2
    vae = AutoencoderKLFlux2.from_pretrained(BASE, subfolder="vae", torch_dtype=torch.bfloat16).to(a.device).eval()
    battery = irdm_battery(a.device)
    feats = {n: [] for n in battery.names}
    for start in range(0, len(ids), a.batch):
        batch = [teacher_input(rows[i], a.manifest.parent) for i in ids[start:start + a.batch]]
        if len({kind for kind, _ in batch}) != 1:
            raise ValueError("Use one input layout per manifest, or --batch 1")
        x = torch.stack([v for _, v in batch]).to(a.device)
        kind = batch[0][0]
        if kind != "rgb":
            x = decode_grid(vae, x) if kind == "flux_grid" else decode_latent(vae, x)
        for n, f in battery(x).items():
            feats[n].append(f.float().cpu())
        if start // a.batch % 20 == 0:
            print(f"rank {a.rank}: {start + len(x)}/{len(ids)}", flush=True)
    image = {n: torch.cat(v) for n, v in feats.items()}
    write(path, dict(indices=torch.tensor(ids), text=text, text_tower=SIGLIP, encoders=battery.names,
                     image=image))
    print("ENCODE_DONE", path, {n: tuple(v.shape) for n, v in image.items()})


if __name__ == "__main__":
    main()
