"""Render the official benchmark prompt sets (HPSv2/HPSv3/IR/DPG/GenEval) with a kale_matching row at 512.

Prompt lists and on-disk layouts come from the old official generators (imported, not copied), so the
official scorers run unchanged. Per-image seed = seed + global index. Shard: list position % world == rank.
usage: official_gen.py ROW OUT_FULL RANK WORLD [benches]
"""
import argparse
import json
import os
from pathlib import Path

import torch

from kale_matching.data.artifacts import read
from kale_matching.eval.images import Images, save_image

import gen_hpsv2_ddmd
import gen_metrics_ddmd

p = argparse.ArgumentParser()
p.add_argument("row")
p.add_argument("out", help="<root>/full")
p.add_argument("rank", type=int)
p.add_argument("world", type=int)
p.add_argument("--benches", default="hpsv2,hpsv3,ir,dpg,geneval")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--subset", action="store_true")
a = p.parse_args()
env = os.environ
src = argparse.Namespace(hpsv3_bench_dir=env["HPSV3_BENCH_DIR"], ir_json=env["IR_JSON"], ir_n_samples=10,
                         dpg_csv=env["DPG_CSV"], geneval_metadata=env["GENEVAL_METADATA"], geneval_n_samples=4,
                         limit=a.limit)


def write_json(path, obj):
    tmp = f"{path}.tmp{a.rank}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def bench_units(bench):
    out = os.path.join(a.out, bench)
    images = os.path.join(out, "images")
    if bench == "hpsv2":
        prompts, styles = gen_hpsv2_ddmd.load_hpsv2_prompts(3200, None)
        if a.limit:
            prompts, styles = prompts[:a.limit], styles[:a.limit]
        units = [{"gid": i, "prompt": s, "img_path": os.path.join(images, f"{i:04d}.png")} for i, s in enumerate(prompts)]
        manifest = [{"idx": i, "style": styles[i], "prompt": prompts[i]} for i in range(len(prompts))]
        return out, units, manifest, {"kind": "flat"}
    units, manifest, fin = gen_metrics_ddmd.load_benchmark(bench, src, images)
    if bench == "geneval":
        for u in units:
            u["img_path"] = os.path.join(out, u["img_path"])
    return out, units, manifest, fin


def subset(bench, units, manifest):
    """Fixed-stride subset (prompt order is grouped by category, so a stride keeps every category)."""
    if bench in ("hpsv2", "hpsv3"):
        k = 4 if bench == "hpsv2" else 10
        return [u for u in units if u["gid"] % k == 0], [m for m in manifest if m["idx"] % k == 0]
    if bench == "ir":  # 100 prompts x 1 sample
        return [u for u in units if u["gid"] % 10 == 0], [m for m in manifest if m["sample_idx"] == 0]
    if bench == "geneval":  # 553 prompts x 1 sample
        return [u for u in units if u["gid"] % 4 == 0], manifest
    if bench == "dpg":  # every 4th item, all 4 quadrants
        return [u for u in units if (u["gid"] // 4) % 4 == 0], manifest[::4]
    raise ValueError(bench)


model = Images(a.row, read(Path(env["POOL"])), "cuda")
for bench in a.benches.split(","):
    out, units, manifest, fin = bench_units(bench)
    if a.subset:
        units, manifest = subset(bench, units, manifest)
    os.makedirs(out, exist_ok=True)
    if a.rank == 0:
        write_json(os.path.join(out, "prompts.json"), manifest)
        if bench == "geneval":
            for i, meta in enumerate(fin["metadatas"]):
                os.makedirs(os.path.join(out, f"{i:05d}", "samples"), exist_ok=True)
                write_json(os.path.join(out, f"{i:05d}", "metadata.jsonl"), meta)
    mine = [u for j, u in enumerate(units) if j % a.world == a.rank and not os.path.exists(u["img_path"])]
    print(f"[rank {a.rank}] {bench}: {len(mine)} to render", flush=True)
    for i in range(0, len(mine), a.batch):
        chunk = mine[i:i + a.batch]
        with torch.no_grad():
            rgb = model.generate([u["prompt"] for u in chunk], [a.seed + u["gid"] for u in chunk])
        for u, x in zip(chunk, rgb):
            save_image(Path(u["img_path"]), x)
        if (i // a.batch) % 50 == 0:
            print(f"[rank {a.rank}] {bench}: {i + len(chunk)}/{len(mine)}", flush=True)
    with open(os.path.join(out, f".gen_done.{a.rank}"), "w") as f:
        f.write("ok\n")
print(f"[rank {a.rank}] GEN_DONE", flush=True)
