"""Run the cache stages with the same encoder list and model as the job launcher."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import yaml
from run import HERE, panel_path, path


def call(module, *args):
    subprocess.run([sys.executable, "-m", "kale_matching." + module, *map(str, args)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["download", "coco", "teacher", "panel", "fd"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--domain", choices=["flux", "sd35", "imagenet"], default="flux")
    p.add_argument("--config", type=Path, default=HERE / "icml2027.yaml")
    p.add_argument("--shard-count", type=int, default=8)
    a, extra = p.parse_known_args()
    cfg = yaml.safe_load(a.config.read_text())
    spec = cfg[a.domain]
    root = a.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    common = ["--root", root, "--domain", a.domain, "--model", spec["base"]]
    enc = ["--encoders", *cfg["encoders"]]
    if a.stage in ("download", "coco", "teacher"):
        call("data.experiment", "generate" if a.stage == "teacher" else a.stage, *common, *extra)
    elif a.stage == "fd":
        call("train.fd", "--panel", panel_path(root), "--shards", path(root, "SHARDS", "shards"),
             "--out", path(root, "FD_STATS", "fd.pt"), *enc, *extra)
    elif a.domain == "imagenet":
        call("data.imagenet", "--root", root, "--landmarks", spec["landmarks"], *enc, *extra)
    else:
        if "PANEL" in os.environ or "SHARDS" in os.environ:
            p.error("Unset PANEL and SHARDS when building a new bank")
        if a.shard_count < 1:
            p.error("Need at least one shard")
        manifest = path(root, "MANIFEST", "teacher.jsonl")
        call("data.experiment", "split", *common, "--manifest", manifest, *extra)
        for rank in range(a.shard_count):
            call("data.encode_panel", "--manifest", manifest, "--out", root / "shards",
                 "--rank", rank, "--world", a.shard_count, "--bf16", *enc)
        call("data.panel_reference", "--manifest", manifest, "--split", root / "split.json",
             "--shards", root / "shards", "--out", root / "panel", "--landmarks", spec["landmarks"],
             "--sigma-scale", 1.)


if __name__ == "__main__":
    main()
