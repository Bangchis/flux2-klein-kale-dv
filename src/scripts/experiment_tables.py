"""Read the measurement tables in docs/experiments.md for plots and TensorBoard."""
from pathlib import Path

REPORT = Path(__file__).resolve().parents[2] / "docs" / "experiments.md"

# Keep plot and TensorBoard series IDs stable across changes to the paper labels.
# Each entry gives the original series, kernel, objective and bandwidth multiplier.
SERIES = {
    "Teacher (25 steps)": ("teacher25", "reference", "teacher25", ""),
    "Public klein (4 steps)": ("four_step", "reference", "four_step", ""),
    "Initial student": ("initial", "reference", "initial", ""),
    "KALE-Matching (joint, fixed λ)": ("joint_fixed", "joint", "kale_fixed", ""),
    "KALE-Matching (joint)": ("joint_ess30", "joint", "kale_ess30", ""),
    "FIFO MMD (joint)": ("joint_mmd", "joint", "mmd", ""),
    "iRDM loss (joint)": ("joint_irdm", "joint", "irdm", ""),
    "KALE-Matching (panel, 0.25×)": ("panel_kale_025", "panel", "kale_ess30", "0.25"),
    "KALE-Matching (panel, 1×)": ("panel_kale_1", "panel", "kale_ess30", "1.0"),
    "KALE-Matching (panel, 2×)": ("panel_kale_2", "panel", "kale_ess30", "2.0"),
    "iRDM loss (panel, 0.25×)": ("panel_irdm_025", "panel", "irdm", "0.25"),
    "iRDM loss (panel, 1×)": ("panel_irdm_1", "panel", "irdm", "1.0"),
}


# Match the printed column headings so captions and table numbers can change freely.
TABLES = {
    "scores": (
        "Method|Step|FD ↓|HPSv2.1 ↑|HPSv3 ↑|Reward ↑|GenEval ↑|DPG ↑|PickScore ↑",
        "run step fd_dinov2 hpsv2_1 hpsv3 image_reward geneval dpg pickscore",
    ),
    "runs": (
        "Method|Hardware|Batch|Updates|GPU-h|Val FD ↓",
        "run devices batch step gpu_hours fd_dinov2",
    ),
    "checkpoints": (
        "Method|Update|Batch|Gradient images|GPU|GPU-h|Val FD ↓",
        "run step batch gradient_images gpu gpu_hours fd_dinov2",
    ),
    "training": (
        "Method|Update|Images|ESS|λ|Inception|MAE|SigLIP2|Grad norm",
        "run step gradient_images ess_fraction lambda raw_inception raw_mae raw_siglip2 grad_norm",
    ),
}


def cells(line):
    # Remove exactly the two outer pipes to preserve empty trailing cells.
    return [cell.strip() for cell in line.strip()[1:-1].split("|")]


def table(name):
    header, columns = TABLES[name]
    blocks = REPORT.read_text(encoding="utf-8").split("\n\n")
    matches = [block.splitlines() for block in blocks
               if block.startswith("|") and cells(block.split("\n", 1)[0]) == header.split("|")]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} table in {REPORT}, found {len(matches)}")
    _, rule, *rows = matches[0]
    if "---" not in rule or not rows:
        raise ValueError(f"Invalid {name} table in {REPORT}")
    keys = columns.split()
    for line in rows:
        row = dict(zip(keys, cells(line), strict=True))
        row["run"], row["kernel"], row["method"], row["sigma_scale"] = SERIES[row["run"]]
        yield row


def checkpoints():
    """Join the sparse subset evaluations to the complete checkpoint timeline."""
    hardware = {row["run"]: row["devices"].split()[0] for row in table("runs")}
    points = {}
    for row in table("checkpoints"):
        key = row["run"], row["step"]
        if key in points:
            raise ValueError(f"Duplicate checkpoint {key}")
        row["gpu_count"] = hardware.get(row["run"], "")
        points[key] = row
    for row in table("scores"):
        checkpoint = points[row["run"], row["step"]]
        if row["fd_dinov2"] != checkpoint["fd_dinov2"]:
            raise ValueError(f"Inconsistent validation FD for {row['run']} at step {row['step']}")
        checkpoint.update(row)
    return points.values()
