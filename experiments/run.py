"""Plan, run, resume or score an explicit subset of the experiment grid."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import yaml

HERE = Path(__file__).resolve().parent
SOURCE = "flux_a30_k64_s0"
CHART_IMAGES = 126_976
BATCHES = (64, 512, 2048)
METHODS = {"fresh": "iRDM", "a30": "KALE-Matching"}
CHART_ENCODERS = ("inception", "mae", "siglip2")
CHART_SETTINGS = dict(base="black-forest-labs/FLUX.2-klein-base-4B", landmarks=8192, lr=2.83e-6,
                      world=2, microbatch=4, grad_divisor=1280, clip=4)
CHART_FIFO = dict(capacity=1024, max_iter=1000, balanced_fifo=True)


@dataclass(frozen=True)
class Job:
    domain: str
    tag: str
    k: int = 64
    seed: int = 0
    chart: bool = False

    @property
    def name(self):
        prefix = "chart" if self.chart else self.domain
        return f"{prefix}_{self.tag}_k{self.k}_s{self.seed}"

    @property
    def loss(self):
        return {"fresh": "irdm", "fifo": "mmd", "fd": "fd"}.get(self.tag, "kale")


def grid(domain):
    if domain != "flux":
        return [Job(domain, tag) for tag in ("a30", "fifo", "fresh")]
    items = [Job(domain, tag) for tag in ("a30", "fifo", "fresh", "a10", "a70", "fd")]
    items.extend(Job(domain, tag, k) for k in (512, 2048) for tag in ("a30", "fifo", "fresh", "fd"))
    items.extend(Job(domain, tag) for tag in ("fix01", "fix1", "fix10"))
    items.extend(Job(domain, tag, seed=2) for tag in ("a30", "replay"))
    return items


def chart_grid():
    # Table 6, panel 1x. Missing extremes first, then the middle and two replications.
    return [Job("flux", tag, k, chart=True) for tag, k in (
        ("fresh", 64), ("a30", 2048), ("fresh", 512), ("a30", 512),
        ("a30", 64), ("fresh", 2048))]


def select(domain, spec):
    jobs = grid(domain)
    if spec == "all" or (not spec and domain != "flux"):
        return jobs
    chart = chart_grid()
    groups = {"chart": chart, "p0": chart[:4], "cross": chart[:2], "middle": chart[2:4], "anchors": chart[4:],
              "controls64": jobs[:6], "efficiency": [j for j in jobs if j.tag in ("a30", "fresh", "fifo", "fd") and j.seed == 0],
              "ess": [j for j in jobs if j.k == 64 and j.loss == "kale"]}
    if domain == "flux":
        if not spec or spec in groups:
            return groups[spec or "chart"]
        jobs += chart
    keys = spec.split(",")
    by_name = {job.name: job for job in jobs}
    if len(keys) != len(set(keys)) or set(keys) - by_name.keys():
        raise ValueError("Use exact, distinct job IDs from plan")
    return [by_name[k] for k in keys]


def path(root, var, default):
    return Path(os.environ.get(var, root / default)).expanduser().resolve()


def panel_path(root):
    pointer = root / "panel/PANEL.txt"
    default = Path(pointer.read_text().strip()) if pointer.is_file() else root / "panel"
    return path(root, "PANEL", default)


def command(j, root, cfg, output, smoke=False):
    d = cfg[j.domain]
    budget = cfg["chart"] if j.chart else d
    if j.chart:
        settings = cfg | d | budget
        interval = budget["save_every"][j.k]
        if (budget["images"] != CHART_IMAGES or interval <= 0 or (CHART_IMAGES // 2) % (j.k * interval)
                or any(settings[k] != v for k, v in (CHART_SETTINGS | CHART_FIFO).items())
                or tuple(cfg["encoders"]) != CHART_ENCODERS):
            raise ValueError("Use the matched Table 6 recipe and save at both 63,488 and 126,976 images")
    if budget["images"] % j.k or j.k % (cfg["world"] * cfg["microbatch"]):
        raise ValueError("Nonintegral update count or microbatch count")
    base = path(root, "PMFH_INIT", d["base"]) if j.domain == "imagenet" else d["base"]
    cmd = ["torchrun", "--standalone", f"--nproc-per-node={cfg['world']}", "--module", "kale_matching.train.irdm",
           "--backbone", j.domain, "--base", base, "--reference", panel_path(root), "--out", output / j.name,
           "--loss", j.loss, "--encoders", *cfg["encoders"], "--microbatch", cfg["microbatch"], "--seed", j.seed,
           "--steps", 3 if smoke else budget["images"] // j.k, "--save-every", 1 if smoke else budget["save_every"][j.k],
           "--rollout", j.k, "--landmarks", d["landmarks"], "--lr", d["lr"], "--clip", cfg["clip"],
           "--grad-divisor", cfg["grad_divisor"]]
    if j.domain != "imagenet":
        cmd.append("--lora")
    if j.loss in ("kale", "mmd"):
        cmd += ["--shards", path(root, "SHARDS", "shards"), "--capacity", cfg["capacity"]]
        balanced = budget["balanced_fifo"] if j.chart else cfg["balanced_fifo"]
        if balanced:
            cmd.append("--balanced-fifo")
    if j.loss == "kale":
        cmd += ["--max-iter", cfg["max_iter"]]
        if j.tag == "replay":
            cmd += ["--replay", output / SOURCE / "lambda_trace.jsonl"]
        else:
            cmd += ["--target-ess", {"a10": .1, "a70": .7}.get(j.tag, .3)]
            if j.tag.startswith("fix"):
                cmd += ["--fixed-factor", {"fix01": .1, "fix1": 1., "fix10": 10.}[j.tag]]
    if j.loss == "fd":
        cmd += ["--fd-stats", path(root, "FD_STATS", "fd.pt"), "--fd-decay", cfg["fd_decay"],
                "--fd-prefill", cfg["fd_prefill"] if not smoke else j.k]
    return list(map(str, cmd))


def check(j, root, cfg, cmd):
    def arg(key):
        return Path(cmd[cmd.index(key) + 1])
    bank = arg("--reference")
    meta = json.loads((bank / "panel.json").read_text())
    spec = meta["config"]
    if spec["sigma_scale"] != 1. or spec["landmarks"] != cfg[j.domain]["landmarks"]:
        raise ValueError("Wrong bandwidth or landmark count")
    if ("per_class" in spec) != (j.domain == "imagenet"):
        raise ValueError("ImageNet and text panels are not interchangeable")
    if not set(cfg["encoders"]).issubset(meta["encoders"]):
        raise ValueError("Incomplete panel")
    files = [bank / "pool.pt"]
    if j.loss != "fd":
        files += [bank / f"{n}_joint_M{spec['landmarks']}.pt" for n in cfg["encoders"]]
    if "--shards" in cmd and not any(arg("--shards").glob("shard_*.pt")):
        raise FileNotFoundError(arg("--shards"))
    if j.domain == "imagenet":
        files.append(arg("--base"))
        from kale_matching.data.experiment import sha
        init_hash = sha(arg("--base"))
        meta_path = root / "init.json"
        if meta_path.is_file() and json.loads(meta_path.read_text())["sha256"] != init_hash:
            raise ValueError("Initial ImageNet weights differ from recorded FD-SIM hash")
    for flag in ("--fd-stats", "--replay"):
        if flag in cmd:
            files.append(arg(flag))
    for f in files:
        if not f.is_file() or not f.stat().st_size:
            raise FileNotFoundError(f)
    if j.chart:
        check_chart_data(root, bank, meta)


def check_chart_data(root, panel, meta):
    """Fail before GPU allocation if training and validation target different teachers."""
    from kale_matching.data.artifacts import digest, read
    from kale_matching.data.cache import manifest
    ref = read(path(root, "REF", "eval_reference.pt"))
    pool = read(path(root, "EVAL_POOL", "eval_pool.pt"))
    rows = manifest(path(root, "MANIFEST", "teacher.jsonl"))
    if (ref["artifact_id"] != pool["artifact_id"] or digest(rows) != ref["manifest_hash"]
            or meta["config"]["manifest_hash"] != ref["manifest_hash"]):
        raise ValueError("Chart requires the same manifest, training panel and evaluation bank")
    train = read(panel / "pool.pt")["rows"].tolist()
    val = ref["split"]["val"]
    if (len(rows) != 100_000 or train != list(ref["split"]["train"]) or len(train) != 92_500
            or len(val) != 2500 or len(set(train).union(val)) != 95_000
            or min(train + val) < 0 or max(train + val) >= len(rows)):
        raise ValueError("Table 6 requires 92,500 matching train rows and 2,500 held-out val rows")


def train(j, root, cfg, out, smoke, resume):
    cmd = command(j, root, cfg, out, smoke)
    dest = out / j.name
    out.mkdir(exist_ok=True, parents=True)
    lock = out / (j.name + ".lock")
    with lock.open("x") as f:
        f.write(f"{os.uname().nodename if hasattr(os, 'uname') else 'local'} pid={os.getpid()}\n")
    try:
        check(j, root, cfg, cmd)
        if (dest / "last.pt").exists() and resume:
            if (dest / f"cost-{int(cmd[cmd.index('--steps') + 1]):06d}.json").exists():
                print("Already complete:", j.name)
                return
            cmd.append("--resume")
        elif dest.exists() and any(dest.iterdir()):
            raise FileExistsError(f"Existing {dest}. Inspect it or use --resume.")
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True)
        with (out / (j.name + ".launch.jsonl")).open("a") as f:
            f.write(json.dumps(dict(time=time.time(), argv=cmd, commit=git.stdout.strip(), config=cfg)) + "\n")
        print(shlex.join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    finally:
        lock.unlink(missing_ok=True)


def evaluate(j, root, out, split, extra, final_only, all_checkpoints=False):
    src = out / j.name
    config = json.loads((src / "config.json").read_text())
    end = src / f"step-{config['steps']:06d}.pt"
    if not end.is_file():
        raise FileNotFoundError(end)
    dest = out / "eval" / j.name / split
    if j.domain == "imagenet":
        subprocess.run([sys.executable, "-m", "kale_matching.eval.imagenet", "--checkpoint", str(end),
                        "--out", str(dest / "metrics.json"), *extra], check=True)
        return
    checkpoints = sorted(src.glob("step-*.pt"))
    if final_only or split == "test":
        checkpoints = [end]
    elif j.chart and not all_checkpoints and config["steps"] * j.k == CHART_IMAGES:
        checkpoints = [src / f"step-{config['steps']//2:06d}.pt", end]
    for ckpt in checkpoints:
        if not ckpt.is_file():
            raise FileNotFoundError(ckpt)
        cmd = [sys.executable, "-m", "kale_matching.eval", "--reference", path(root, "REF", "eval_reference.pt"),
               "--pool", path(root, "EVAL_POOL", "eval_pool.pt"), "--manifest", path(root, "MANIFEST", "teacher.jsonl"),
               "--checkpoint", ckpt, "--split", split, "--out", dest / ckpt.stem,
               "--seed", "0", "--bootstrap", "0"]
        subprocess.run([str(x) for x in cmd] + (extra if ckpt == end else []), check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "check", "train", "eval"])
    p.add_argument("--config", type=Path, default=HERE / "icml2027.yaml")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--domain", choices=["flux", "sd35", "imagenet"], default="flux")
    p.add_argument("--jobs", help="FLUX batch study: p0 (four missing), cross, middle, anchors, chart (all six). "
                   "Previous study: all, controls64, efficiency, ess. Or comma-separated run IDs.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    scoring = p.add_mutually_exclusive_group()
    scoring.add_argument("--final-only", action="store_true")
    scoring.add_argument("--all-checkpoints", action="store_true", help="Also score intermediate chart checkpoints")
    p.add_argument("--split", choices=["val", "test"], default="val")
    a, extra = p.parse_known_args()
    if extra and a.action != "eval":
        p.error(f"Unexpected arguments {extra}")
    if not a.jobs and a.action in ("train", "eval"):
        p.error("Specify --jobs explicitly")
    root = a.root.expanduser().resolve()
    out = root / ("smoke" if a.smoke else "runs")
    cfg = yaml.safe_load(a.config.read_text())
    for j in select(a.domain, a.jobs):
        if a.action == "train":
            train(j, root, cfg, out, a.smoke, a.resume)
        elif a.action == "eval":
            evaluate(j, root, out, a.split, extra, a.final_only, a.all_checkpoints)
        else:
            cmd = command(j, root, cfg, out, a.smoke)
            print(j.name, shlex.join(cmd))
            if a.action == "check":
                check(j, root, cfg, cmd)


if __name__ == "__main__":
    main()
