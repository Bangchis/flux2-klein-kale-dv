"""Merge evaluation rows and paired differences into a long-form comparison table."""
import argparse
import csv
import json
from pathlib import Path


def collect(paths):
    for path in paths:
        run = json.loads(path.read_text(encoding="utf-8"))
        common = {key: run[key] for key in ("checkpoint", "split", "seed", "gradient_images", "gpu_hours")}
        floor = run["teacher_floor"]
        for name in ("fd_dinov2", "kid_dinov2"):
            yield dict(**common, metric=name, comparison="teacher noise floor", value=floor[name],
                       n_images=floor["n_per_side"])
        for baseline, metrics in [("", run["scores"]), *run["paired_differences"].items()]:
            for name, metric in metrics.items():
                lo, hi = metric["ci95"] or (None, None)
                yield dict(**common, metric=name, comparison=baseline, value=metric["value"],
                           ci_low=lo, ci_high=hi, n_prompts=metric["n_prompts"],
                           n_images=metric.get("n_images", metric.get("n_observations")),
                           separation=metric.get("separation"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["checkpoint", "split", "seed", "metric", "comparison", "value", "ci_low", "ci_high",
              "n_prompts", "n_images", "separation", "gradient_images", "gpu_hours"]
    with a.out.open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, fieldnames=fields)
        table.writeheader()
        table.writerows(collect(a.reports))
