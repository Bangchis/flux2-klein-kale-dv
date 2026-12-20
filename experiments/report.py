"""Collate only observed measurements. Keep unscored and partial jobs explicit."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

from run import chart_grid, grid


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def collect(out, domain, split, *, chart=False):
    summary, points, traces = [], [], []
    streams = {}
    recipe = None
    bank = None
    for j in chart_grid() if chart else grid(domain):
        root = out / j.name
        row = dict(run=j.name, method=j.tag, K=j.k, seed=j.seed, status="missing")
        summary.append(row)
        if not (root / "config.json").exists():
            continue
        c = read(root / "config.json")
        if (c["loss"], c["seed"], c["rollout"]) != (j.loss, j.seed, j.k):
            raise ValueError(f"Wrong run identity in {root}")
        if chart:
            from batch_chart import recipe_key
            setup = read(root / "setup-000000.json")
            signature = recipe_key(j, c, setup)
            row.update(gpu=setup["gpu"], panel_manifest_hash=setup["panel_manifest_hash"])
            if recipe is not None and signature != recipe:
                raise ValueError(f"Different panel, hardware or training settings in {j.name}")
            recipe = signature
        log = root / "metrics.jsonl"
        row["status"] = "partial"
        if not log.exists():
            continue
        steps = [json.loads(s) for s in log.read_text().splitlines()]
        if not steps:
            continue
        if [s["step"] for s in steps] != list(range(1, len(steps)+1)):
            raise ValueError(f"Discontinuous log for {j.name}")
        for s in steps:
            key = (j.k, j.seed, s["step"])
            if chart and not s.get("sample_hash"):
                raise ValueError(f"Missing prompt/noise sample hash in {j.name}")
            if "sample_hash" in s and streams.setdefault(key, s["sample_hash"]) != s["sample_hash"]:
                raise ValueError(f"Unpaired samples in {j.name}, step {key[-1]}")
        end = steps[-1]["step"]
        if chart and end > c["steps"]:
            raise ValueError(f"Too many updates in {j.name}")
        final = (root / f"step-{end:06d}.pt").is_file() and end == c["steps"]
        row.update(steps=end, attempted_images=end*j.k, skipped=sum(s["skipped"] for s in steps),
                   seconds_per_step=mean(s["seconds"] for s in steps),
                   images_s=j.k / mean(s["seconds"] for s in steps))
        if final:
            row["status"] = "trained"
        times = sorted(s["seconds"] for s in steps[5:])
        if times:
            row.update(median_s=median(times), p95_s=times[math.ceil(.95 * len(times))-1])
        for name in ("allocated_gib", "reserved_gib"):
            if name in steps[0]:
                row[name] = max(s[name] for s in steps)
                for r in range(c["world"]):
                    row[f"{name}_rank{r}"] = max(s["by_rank"][r][name] for s in steps)
        for name in ("critic_s", "calibration_s", "generation_s", "encoding_s",
                     "forward_backward_s", "optimizer_s", "communication_s"):
            if name in steps[0]:
                row[name] = mean(s[name] for s in steps)
        cost = root / f"cost-{end:06d}.json"
        row["gpu_hours"] = read(cost)["gpu_hours"] if cost.exists() else steps[-1]["gpu_hours"]
        trace = root / "lambda_trace.jsonl"
        if trace.exists():
            failed = 0
            for item in map(json.loads, trace.read_text().splitlines()):
                for enc, temp in item["lambda"].items():
                    if not item["skipped"]:
                        failed += item["critic_solve_failed"][enc]
                    traces.append(dict(run=j.name, encoder=enc, fit=item["step"], temperature=temp,
                                       ess=item["ess_frac"][enc], target=item["target"], skipped=item["skipped"]))
            row["failed_fits"] = failed
        eval_root = out / "eval" / j.name / split
        if domain == "imagenet":
            if (eval_root / "metrics.json").exists() and final:
                m = read(eval_root / "metrics.json")
                row.update(sw14=m["sw"]["swr14"], sw4=m["sw_heldout"], mmd14=m["mmd"]["mmdr14"],
                           win_rate=m["win_rate"], pickscore=m["pickscore"], status="scored")
            continue
        seen = set()
        for path in sorted(eval_root.glob("step-*/*/metrics.json")):
            m = read(path)
            step = int(path.parents[1].name.split("-")[1])
            if step in seen or m["split"] != split or m["seed"] != 0 or m["gradient_images"] != step*j.k:
                raise ValueError(f"Duplicate or inconsistent evaluation {path}")
            seen.add(step)
            cost = root / f"cost-{step:06d}.json"
            hours = read(cost)["gpu_hours"] if cost.exists() else m["gpu_hours"]
            scores = {key: m["scores"][key]["value"] for key in
                      ("fd_dinov2", "kid_dinov2", "geneval", "image_reward") if key in m["scores"]}
            if chart:
                from batch_chart import evaluation_key
                signature = evaluation_key(m)
                if not row["panel_manifest_hash"] or m["manifest_hash"] != row["panel_manifest_hash"]:
                    raise ValueError(f"Training and evaluation manifests differ in {j.name}")
                if bank is not None and bank != signature:
                    raise ValueError(f"Different evaluation bank in {j.name}")
                bank = signature
                if not 0 < step <= end or not (root / f"step-{step:06d}.pt").is_file():
                    raise ValueError(f"Unmatched checkpoint for {path}")
                if any(s["skipped"] for s in steps[:step]):
                    raise ValueError(f"Skipped update before {path}, the image budget differs")
                row.update(artifact_id=m["artifact_id"], panel_id=Path(c["reference"]).name)
            points.append(dict(run=j.name, step=step, gpu_hours=hours, **scores))
            if final and step == end:
                row.update(**scores, status="scored" if chart or len(scores) == 4 else "partial eval")
    return summary, points, traces


def charts(dest, summary, points, traces):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    def plot(rows, x, y, group, xlabel, ylabel, filename):
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        lines = {}
        for r in rows:
            if r.get(y) is not None and r.get(x) is not None:
                lines.setdefault(group(r), []).append((r[x], r[y]))
        if not lines:
            plt.close(fig)
            return
        for label, data in lines.items():
            ax.plot(*zip(*sorted(data)), label=label, marker="o" if len(data) < 10 else None)
        if x == "K":
            ax.set_xscale("log", base=2)
            ax.set_xticks([64, 512, 2048], ["64", "512", "2048"])
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
        fig.tight_layout()
        fig.savefig(dest / (filename + ".png"), dpi=160)
        plt.close(fig)

    core = [r for r in summary if r["method"] in ("a30", "fifo", "fd", "fresh") and r["seed"] == 0
            and r["status"] not in ("missing", "partial")]
    ids = {r["run"] for r in core}
    plot(core, "K", "seconds_per_step", lambda r: r["method"], "Global K", "Seconds / update", "time")
    plot(core, "K", "allocated_gib", lambda r: r["method"], "Global K", "Peak allocated GiB / GPU", "memory")
    plot([r for r in points if r["run"] in ids], "gpu_hours", "fd_dinov2", lambda r: r["run"],
         "GPU-hours", "FD-DINOv2", "fd_cost")
    ess_ids = {r["run"] for r in summary if r["K"] == 64 and r["method"] not in ("fifo", "fresh", "fd")}
    plot([r for r in points if r["run"] in ess_ids], "step", "fd_dinov2", lambda r: r["run"],
         "Update", "FD-DINOv2", "fd_step")
    for encoder in sorted({r["encoder"] for r in traces}):
        data = [r for r in traces if r["run"] in ess_ids and r["encoder"] == encoder and not r["skipped"]]
        targets = [dict(run=f"target {t}", fit=x, ess=t) for t in sorted({r["target"] for r in data if r["target"]})
                   for x in (0, max(r["fit"] for r in data))]
        plot(data, "fit", "temperature", lambda r: r["run"], "Fit index", "Lambda", "lambda_" + encoder)
        plot(data + targets, "fit", "ess", lambda r: r["run"], "Fit index", "ESS fraction", "ess_" + encoder)


def report(out, domain, split, dest):
    dest.mkdir(parents=True, exist_ok=True)
    summary, points, traces = collect(out, domain, split)
    table(dest / "summary.csv", summary)
    table(dest / "checkpoints.csv", points)
    table(dest / "trace.csv", traces)
    if domain == "flux":
        core = [r for r in summary if r["method"] in ("a30", "fifo", "fd", "fresh") and r["seed"] == 0]
        table(dest / "efficiency.csv", core)
        table(dest / "table4.csv", [r for r in core if r["method"] != "fd"])
        fixed = [r for r in summary if r["method"].startswith("fix")]
        if split == "val" and all("fd_dinov2" in r for r in fixed):
            print("B1 by final validation FD:", min(fixed, key=lambda r: r["fd_dinov2"])["run"])
    charts(dest, summary, points, traces)


def batch_report(out, use_table6=False):
    from batch_chart import matched_rows, plot_batch
    summary, points, _ = collect(out, "flux", "val", chart=True)
    dest = out / "reports" / "val" / ("batch_with_table6" if use_table6 else "batch")
    rows, pairs = matched_rows(summary, points, use_table6)
    dest.mkdir(parents=True, exist_ok=True)
    table(dest / "batch_size.csv", rows)
    table(dest / "paired_fd.csv", pairs)
    table(dest / "training.csv", summary)
    table(dest / "checkpoints.csv", points)
    plot_batch(dest, rows)
    print(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--domain", choices=["flux", "sd35", "imagenet"], default="flux")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--chart", action="store_true", help="FLUX validation FD vs training batch size at equal budgets")
    p.add_argument("--table6", action="store_true", help="Include identified historical observations from Table 6")
    a = p.parse_args()
    out = a.root / ("smoke" if a.smoke else "runs")
    if a.chart or a.table6:
        if a.domain != "flux" or a.split != "val" or a.smoke:
            p.error("The chart requires production FLUX validation runs")
        batch_report(out, a.table6)
    else:
        report(out, a.domain, a.split, out / "reports" / a.split)
