"""Index existing run2a .pt shards; leave all original files in place."""
import argparse
import json
import os
from pathlib import Path

from .artifacts import read
from .cache import prompt_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", required=True, type=Path)
    p.add_argument("--glob", default="*.pt")
    p.add_argument("--caption-key", required=True)
    p.add_argument("--image-key", required=True)
    p.add_argument("--layout", choices=["rgb_uint8", "rgb01", "flux_grid", "flux_tokens", "vae_latent"],
                   required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    paths = sorted(a.shards.glob(a.glob))
    if not paths:
        p.error("No matching teacher shards")
    rows = []
    for path in paths:
        shard = read(path)
        if a.caption_key not in shard:
            p.error(f"{path.name}: raw captions missing; supply the original captions before continuing")
        captions = shard[a.caption_key]
        if not isinstance(captions, (tuple, list)) or len(captions) != len(shard[a.image_key]):
            p.error(f"{path.name}: caption and endpoint rows must correspond one-to-one")
        for i, s in enumerate(captions):
            prompt_id(s)
            rows.append(dict(caption=s, shard=os.path.relpath(path.resolve(), a.out.parent.resolve()),
                             key=a.image_key, index=i, layout=a.layout))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows from {len(paths)} shards -> {a.out}")


if __name__ == "__main__":
    main()
