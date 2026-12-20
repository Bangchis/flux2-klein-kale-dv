"""Decode a few manifest rows to PNG so a human can check x_T matches its caption."""
import json, sys
from pathlib import Path
import torch
from diffusers import AutoencoderKLFlux2
from kale_matching.data.cache import teacher_input
from kale_matching.models.sampling import decode_grid
from kale_matching.models.student import BASE
from kale_matching.eval.images import save_image

manifest, out, device = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
from kale_matching.data.cache import manifest as load
rows = load(manifest)
assert len(rows) == 100000, len(rows)
picks = [0, 1, 12345, 99999]
vae = AutoencoderKLFlux2.from_pretrained(BASE, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
with torch.no_grad():
    for i in picks:
        kind, x = teacher_input(rows[i], manifest.parent)
        img = decode_grid(vae, x[None].to(device))[0]
        save_image(out / f"row{i:06d}.png", img)
        print(i, kind, tuple(img.shape), round(img.mean().item(), 3), rows[i]["caption"][:90])
