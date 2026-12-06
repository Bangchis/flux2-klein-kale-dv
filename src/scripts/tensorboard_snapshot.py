"""Export the published aggregate points for TensorBoard. X-axis is gradient images."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from torch.utils.tensorboard import SummaryWriter

RESULT = Path(__file__).resolve().parents[2] / "result"


def export(out):
    points = defaultdict(list)
    for filename, prefix, fields in [
        ("checkpoints.csv", "eval", ["fd_dinov2", "hpsv2_1", "hpsv3", "image_reward", "geneval",
                                     "dpg", "pickscore", "gpu_hours"]),
        ("training.csv", "train", ["ess_fraction", "lambda", "raw_inception", "raw_mae",
                                   "raw_siglip2", "grad_norm"]),
    ]:
        with (RESULT / filename).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                for field in fields:
                    if row[field]:
                        tag = "budget/gpu_hours" if field == "gpu_hours" else f"{prefix}/{field}"
                        points[row["run"]].append((int(row["gradient_images"]), tag, float(row[field])))
    for run, values in points.items():
        folder = out / run
        folder.mkdir(parents=True, exist_ok=True)
        # Only replace this exporter's file. A repeat export must not duplicate points.
        with TemporaryDirectory(dir=folder) as tmp:
            with SummaryWriter(tmp) as writer:
                for images, tag, value in sorted(values):
                    writer.add_scalar(tag, value, images)
            next(Path(tmp).glob("events.out.tfevents.*")).replace(folder / "events.out.tfevents.handoff")
    print(f"Exported {sum(map(len, points.values()))} reported scalars in {len(points)} runs to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULT / "tensorboard" / "handoff-20261206")
    export(parser.parse_args().out)
