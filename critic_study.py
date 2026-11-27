"""Independent buffers, held-out witness correlations and a frozen offline null."""
import argparse
import csv
import math
from pathlib import Path
import statistics
import time

import torch

from data import read, write
from kale import Kernel, solve


def correlation(x, y):
    x, y = x - x.mean(), y - y.mean()
    denom = x.norm() * y.norm()
    if denom.item() <= 1e-24:
        return None
    return ((x @ y) / denom).clamp(-1, 1).item()


def select(rows):
    valid = [r for r in rows if r.get("error") is None
             and r["corr_fake"] is not None and r["corr_teacher"] is not None]
    if not valid:
        raise ValueError("No converged study row with a nonconstant witness")
    order = lambda r: (math.inf if r["lambda"] is None else r["lambda"], r["capacity"])
    pass_rows = [r for r in valid if min(r["corr_fake"], r["corr_teacher"]) >= .8]
    if pass_rows:
        return min(pass_rows, key=order), False
    best = sorted(valid, key=order)
    return max(best, key=lambda r: min(r["corr_fake"], r["corr_teacher"])), True


@torch.no_grad()
def feature_bank(kernel, z, chunk=256):
    return torch.cat([kernel.features(batch) for batch in z.split(chunk)])


def study(bank, pool, device="cuda", sizes=(1024, 4096, 8192), factors=(.3, 1., 3., 10., 30.),
          holdout=5000, null_draws=5, seed=100, max_iter=80):
    if pool["artifact_id"] != bank["artifact_id"]:
        raise ValueError("Step-0 pool and reference artifact differ")
    largest = max(sizes)
    if (min(sizes) < 2 or holdout < 2 or null_draws < 2 or largest > len(bank["train_z"])
            or len(pool["z"]) < 2 * largest + holdout):
        raise ValueError("Need two disjoint buffers, an unused fake holdout and enough train rows")
    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(pool["z"]), generator=rng)
    kernel = Kernel(bank["kernel"], device)
    fake = feature_bank(kernel, pool["z"][perm[:2 * largest + holdout]])
    dev = feature_bank(kernel, bank["dev_z"])
    unused = fake[2 * largest:]
    mmd = solve(kernel, fake[:largest].mean(0), math.inf)
    s = (kernel.ref @ mmd.beta).std().item()
    if not math.isfinite(s) or s <= 0:
        raise ValueError("Step-0 MMD witness has zero or invalid reference standard deviation")
    rows = []
    for n in sizes:
        p = fake[:n].mean(0)
        p2 = fake[largest:largest + n].mean(0)
        null_means = [kernel.ref[torch.randperm(len(kernel.ref), generator=rng)[:n]].mean(0)
                      for _ in range(null_draws)]
        for lam in [f * s for f in factors] + [math.inf]:
            row = dict(capacity=n, arm="mmd" if lam == math.inf else "kale",
                       **{"lambda": None if lam == math.inf else lam})
            rows.append(row)
            try:
                fit = solve(kernel, p, lam, max_iter=max_iter)
                other = solve(kernel, p2, lam, max_iter=max_iter)
                null = [solve(kernel, q, lam, max_iter=max_iter).metrics for q in null_means]
            except ArithmeticError as exc:
                row["error"] = str(exc)
                continue
            js = [v["critic_J"] for v in null]
            avg, sd = statistics.mean(js), statistics.stdev(js)
            row.update(signal_J=fit.metrics["critic_J"], ess=fit.metrics["ess_frac"],
                       null_J=avg, null_sd=sd, null_ess=statistics.mean(v["ess_frac"] for v in null),
                       null_z=(fit.metrics["critic_J"] - avg) / sd if sd > 0 else None,
                       corr_fake=correlation(unused @ fit.beta, unused @ other.beta),
                       corr_teacher=correlation(dev @ fit.beta, dev @ other.beta),
                       null_mmd2=2 * avg if lam == math.inf else None)
            print(f"n={n} lambda={lam:.4g} J={row['signal_J']:.5g} ESS={row['ess']:.3f}", flush=True)
    selected, fallback = select(rows)
    return dict(artifact_id=bank["artifact_id"], pool_id=pool["pool_id"], scale_s=s, seed=seed,
                fake_holdout=holdout, teacher_dev=len(dev), null_draws=null_draws,
                selection_fallback=fallback, selected=selected, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--sizes", type=int, nargs="+", default=[1024, 4096, 8192])
    p.add_argument("--holdout", type=int, default=5000)
    p.add_argument("--max-iter", type=int, default=80)
    a = p.parse_args()
    start = time.monotonic()
    report = study(read(a.reference), read(a.pool), a.device, a.sizes,
                   holdout=a.holdout, max_iter=a.max_iter)
    report["seconds"] = time.monotonic() - start
    report["gpu_hours"] = report["seconds"] / 3600 if torch.device(a.device).type == "cuda" else 0.
    write(a.out / "study.json", report)
    with (a.out / "study.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in report["rows"] for k in r)))
        out.writeheader()
        out.writerows(report["rows"])
    print("Selected", report["selected"])


if __name__ == "__main__":
    main()
