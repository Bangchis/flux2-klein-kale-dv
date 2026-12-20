"""Save evaluation adapters and resume training from an atomic last.pt."""
from dataclasses import dataclass
import json

from kale_matching.data.artifacts import read, write

from .buffer import Buffer


@dataclass
class Progress:
    step: int = 0
    seconds: float = 0.
    drift_sum: float = 0.


def trim_metrics(path, step):
    """A crash can leave newer rows or an unfinished line after the last checkpoint."""
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            if json.loads(line)["step"] <= step:
                kept.append(line)
        except json.JSONDecodeError:
            break
    path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")


def initialize_state(out, config, pool, student, optimizer, kernel, beta, *, resume, rank):
    progress = Progress()
    source, cursor = pool, 0
    if resume:
        source = read(out / "last.pt")
        if source["config"] != config:
            raise ValueError("Resume requires the original run configuration and artifacts")
        student.load_adapter(source["adapter"])
        optimizer.load_state_dict(source["optimizer"])
        beta.copy_(source["beta"])
        progress = Progress(source["step"], source["seconds"], source["drift_sum"])
        cursor = source["cursor"]
        if rank == 0:
            trim_metrics(out / "metrics.jsonl", progress.step)

    buffer = None
    if rank == 0:
        capacity = config["capacity"]
        buffer = Buffer(capacity, source["z"][:capacity].to(beta.device),
                        source["ids"][:capacity].to(beta.device), kernel=kernel, cursor=cursor)
    return progress, buffer


def save_checkpoint(out, config, student, optimizer, beta, buffer, progress, gpu_hours):
    images = progress.step * config["batch"]
    record = dict(config=config, adapter=student.adapter_state(), step=progress.step,
                  gpu_hours=gpu_hours, images_with_grad=images)
    write(out / f"step-{progress.step:06d}.pt", record)
    write(out / "last.pt", dict(**record, optimizer=optimizer.state_dict(), beta=beta.cpu(),
                                seconds=progress.seconds, drift_sum=progress.drift_sum,
                                cursor=buffer.cursor, z=buffer.z.cpu(), ids=buffer.ids.cpu()))
    print(f"step={progress.step} images={images} GPU-h={gpu_hours:.4f}", flush=True)
