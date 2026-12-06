"""Index existing run2a .pt or .safetensors shards; leave all original files in place."""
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
    p.add_argument("--captions", type=Path,
                   help="JSONL with one row per cached sample, in sorted-shard row order; "
                        "--caption-key then names its caption field")
    a = p.parse_args()
    paths = sorted(a.shards.glob(a.glob))
    if not paths:
        p.error("No matching teacher shards")
    external = None
    if a.captions is not None:
        lines = a.captions.read_text(encoding="utf-8").splitlines()
        external = [json.loads(s)[a.caption_key] for s in lines if s.strip()]
    rows = []
    for path in paths:
        shard = read(path)
        if external is not None:
            captions = external[len(rows):len(rows) + len(shard[a.image_key])]
        elif a.caption_key not in shard:
            p.error(f"{path.name}: raw captions missing; supply the original captions before continuing")
        else:
            captions = shard[a.caption_key]
        if not isinstance(captions, (tuple, list)) or len(captions) != len(shard[a.image_key]):
            p.error(f"{path.name}: caption and endpoint rows must correspond one-to-one")
        for i, s in enumerate(captions):
            prompt_id(s)
            rows.append(dict(caption=s, shard=os.path.relpath(path.resolve(), a.out.parent.resolve()),
                             key=a.image_key, index=i, layout=a.layout))
    if external is not None and len(external) != len(rows):
        p.error(f"--captions has {len(external)} rows but the shards hold {len(rows)}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as f:
        for r in rows:
            # ASCII escapes keep U+2028 and similar inside a row; readers split with splitlines().
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} rows from {len(paths)} shards -> {a.out}")


if __name__ == "__main__":
    main()
