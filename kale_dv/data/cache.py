"""Teacher-cache input, prompt identity and train/dev/val/test splits."""
from functools import lru_cache
import json
from pathlib import Path
import random
import unicodedata

import torch

from .artifacts import digest, read


def prompt_id(s):
    if not isinstance(s, str) or not s.strip():
        raise ValueError("Raw caption missing. Supply original captions before preparing the cache.")
    return digest(" ".join(unicodedata.normalize("NFKC", s).casefold().split()))


def manifest(path):
    rows = [json.loads(s) for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("caption"), str):
            raise ValueError(f"Manifest row {i} needs a raw caption")
        prompt_id(row["caption"])
    return rows


def split_rows(captions, seed=0, holdout=2500, external=()):
    groups = {}
    for i, caption in enumerate(captions):
        groups.setdefault(prompt_id(caption), []).append(i)
    if holdout < 1 or len(captions) <= 3 * holdout or len(groups) < 4:
        raise ValueError("Insufficient rows or distinct prompts for all four splits")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    splits = {s: [] for s in ("dev", "val", "test", "train")}
    for key in keys:
        dest = next((s for s in ("dev", "val", "test")
                     if len(groups[key]) <= holdout - len(splits[s])), "train")
        splits[dest].extend(groups[key])
    if not splits["train"] or any(len(splits[s]) != holdout for s in ("dev", "val", "test")):
        raise ValueError("Could not fill exact holdouts without dividing duplicate-caption groups")
    if {prompt_id(s) for s in external} & {prompt_id(captions[i]) for i in splits["train"]}:
        raise ValueError("Training captions overlap external evaluation prompts")
    return {s: sorted(v) for s, v in splits.items()}


@lru_cache(maxsize=4)
def open_shard(path):
    return read(path)


def teacher_input(row, root):
    """PNG/JPEG, or an indexed row of a torch shard. Keys are declared by the manifest."""
    if "image" in row:
        from PIL import Image
        import numpy as np
        with Image.open(root / row["image"]) as im:
            rgb = torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)
        return "rgb", rgb.float() / 255
    shard = open_shard(root / row["shard"])
    x = shard[row["key"]][int(row["index"])]
    layout = row["layout"]
    if layout == "rgb_uint8" and x.dtype == torch.uint8 and x.ndim == 3 and x.shape[0] == 3:
        return "rgb", x.float() / 255
    if layout == "rgb01" and x.ndim == 3 and x.shape[0] == 3 and x.min() >= 0 and x.max() <= 1:
        return "rgb", x.float()
    if layout == "vae_latent" and x.ndim == 3 and x.shape[0] == 32:
        return "vae_latent", x
    if layout == "flux_grid" and x.ndim == 3 and x.shape[0] == 128:
        return "flux_grid", x
    if layout == "flux_tokens" and x.ndim == 2 and x.shape[1] == 128:
        import math
        h = math.isqrt(x.shape[0])
        if h * h == x.shape[0]:
            return "flux_grid", x.T.reshape(-1, h, h)
    raise ValueError(f"Cache row disagrees with declared layout {layout!r}: {tuple(x.shape)}, {x.dtype}")
