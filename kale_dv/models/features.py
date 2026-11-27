"""Frozen FD image encoders, SigLIP2 text encoder and joint feature normalization."""
import math
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


SIGLIP = "google/siglip2-so400m-patch16-256"
IMAGE_TOWERS = [("vit_so400m_patch16_siglip_256.v2_webli", 256),
                ("vit_large_patch16_224.mae", 224), ("inception", 299)]


def joint_features(image_blocks, text, text_weight=1.0):
    if not image_blocks or text_weight < 0 or not math.isfinite(text_weight):
        raise ValueError("Expected image features and a finite nonnegative text weight")
    blocks = [F.normalize(x.float(), dim=1) for x in image_blocks]
    blocks.append(text_weight * F.normalize(text.detach().float(), dim=1))
    return F.normalize(torch.cat(blocks, dim=1), dim=1)


class ImageFeatures(nn.Module):
    def __init__(self, device, fp32=True):
        super().__init__()
        if "FD_LOSS_ROOT" in os.environ:
            sys.path.insert(0, str(Path(os.environ["FD_LOSS_ROOT"]).resolve()))
        from frechet_distance.repr_models import load_repr_model
        self.towers = nn.ModuleList([load_repr_model(name, device=device, target_size=size)[0]
                                     for name, size in IMAGE_TOWERS])
        self.eval().requires_grad_(False)
        self.fp32 = fp32

    def forward(self, pixels, text, text_weight):
        with torch.autocast(pixels.device.type, dtype=torch.bfloat16, enabled=not self.fp32):
            blocks = [tower(pixels.float())[0] for tower in self.towers]
        return joint_features(blocks, text, text_weight)


@torch.no_grad()
def encode_text(captions, device, batch=64):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SIGLIP)
    model = AutoModel.from_pretrained(SIGLIP).text_model.eval().to(device)
    unique = list(dict.fromkeys(captions))
    encoded = []
    for i in range(0, len(unique), batch):
        inputs = tok(unique[i:i + batch], padding="max_length", truncation=True,
                     max_length=model.config.max_position_embeddings, return_tensors="pt")
        out = model(**inputs.to(device)).pooler_output
        encoded.append(out.float().cpu())
    lookup = {s: i for i, s in enumerate(unique)}
    return torch.cat(encoded)[[lookup[s] for s in captions]]
