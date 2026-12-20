"""Keep the fit before update 1 and every subsequent temperature in order."""
import hashlib
import json
import math
from pathlib import Path

from .checkpoints import trim_metrics


def load_schedule(path, names, steps):
    raw = Path(path).read_bytes()
    values = []
    for index, line in enumerate(raw.splitlines()):
        row = json.loads(line)
        if row["step"] != index or row.get("skipped") or row.get("mode") != "adaptive":
            raise ValueError(f"Need a contiguous, unskipped adaptive trajectory from fit 0 (fit {index})")
        if set(row["lambda"]) != set(names):
            raise ValueError("Temperature schedule has different encoders")
        if not all(isinstance(v, (float, int)) and math.isfinite(v) and v > 0 for v in row["lambda"].values()):
            raise ValueError("Invalid replay temperature")
        values.append(row["lambda"])
    if len(values) < steps + 1:
        raise ValueError(f"Replay requires fits 0 through {steps}")
    return values, hashlib.sha256(raw).hexdigest()


def setup(a, names, config):
    if a.loss != "kale":
        if a.replay or a.fixed_factor is not None:
            raise ValueError("Temperature controls require --loss kale")
        return
    a.schedule = None
    a.temperature = "adaptive"
    if a.replay:
        source_settings = a.replay.parent / "config.json"
        if source_settings.is_file():
            source = json.loads(source_settings.read_text())
            for k in ("base", "lora", "reference", "rollout", "capacity", "landmarks", "world",
                      "microbatch", "balanced_fifo", "backbone"):
                if source.get(k) != config.get(k):
                    raise ValueError(f"Schedule and replay disagree on {k}")
        a.schedule, config["schedule_sha256"] = load_schedule(a.replay, names, a.steps)
        a.temperature = "replay"
        config.update(temperature="replay", target_ess=None)
    elif a.fixed_factor is not None:
        if not math.isfinite(a.fixed_factor) or a.fixed_factor <= 0:
            raise ValueError("Expected positive finite fixed factor")
        a.temperature = "fixed"
        config.update(temperature="fixed", fixed_factor=a.fixed_factor,
                      initial_target=a.target_ess, target_ess=None)


def record(a, critic, step, skipped=False, resume=False):
    if a.loss != "kale":
        return
    path = a.out / "lambda_trace.jsonl"
    if resume:
        if path.exists():
            trim_metrics(path, step)
        return  # A legacy checkpoint lacks the initial fit. Never invent it.
    stats = critic.logs()
    row = dict(step=step, mode=a.temperature, skipped=skipped,
               target=a.target_ess if a.temperature == "adaptive" else None)
    for key in ("lambda", "ess_frac", "stationarity", "critic_solve_failed"):
        row[key] = {name: stats[f"{key}/{name}"] for name in critic.kernels}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
