"""Rebuild the two public figures from the reported checkpoint summaries."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

RESULT = Path(__file__).resolve().parents[2] / "result"
INK, GREY, GRID = "#132943", "#50647A", "#DBE4EC"
TEAL, ORANGE, BLUE = "#00786C", "#B94A19", "#345EBA"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": GREY,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": GRID, "axes.axisbelow": True})


def save(fig, name, title, subtitle, note):
    fig.text(.045, .915, title, fontsize=18, weight="bold")
    fig.text(.045, .855, subtitle, color=GREY)
    fig.text(.045, .04, note, fontsize=10, color=GREY)
    fig.savefig(RESULT / "figures" / name, dpi=170, facecolor="white")
    plt.close(fig)


def budget(rows):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    fig.subplots_adjust(left=.11, right=.92, top=.73, bottom=.21)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(27000, 820000)
    ax.set_ylim(140, 2550)
    ax.set_xticks([31744, 63488, 126976, 253952, 507904, 634880],
                  ["32k", "63k", "127k", "254k", "508k", "635k"])
    ticks = [200, 300, 500, 1000, 2000]
    ax.set_yticks(ticks, [f"{v:,}" for v in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="y", color=GRID)
    ax.axvline(126976, color="#91A2B5", lw=1.2, ls="--")
    ax.set_xlabel("Cumulative gradient images", labelpad=9)
    ax.set_ylabel("DINOv2 FD (lower is better)", labelpad=10)
    for name, label, color, marker in [
        ("panel_kale_1", "KALE-DV  ·  64 images/update", TEAL, "o"),
        ("panel_irdm_1", "iRDM loss  ·  2,048 images/update", ORANGE, "s"),
    ]:
        data = sorted((int(r["gradient_images"]), float(r["fd_dinov2"]))
                      for r in rows if r["run"] == name and r["fd_dinov2"])
        x, y = zip(*data)
        ax.plot(x, y, marker=marker, color=color, lw=2.4, ms=8, mec="white", label=label)
        for images, fd in data:
            offset = (8, 4) if name == "panel_irdm_1" else (1, 10)
            ax.annotate(f"{fd:g}", (images, fd), xytext=offset, textcoords="offset points",
                        color=color, fontsize=10, weight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, borderaxespad=0)
    save(fig, "budget.png", "Teacher match by training budget",
         "FLUX.2 klein base LoRA   /   3 encoders   /   σ = 1 × median   /   2 × H100   /   seed 0",
         "2,500 validation pairs. Both axes are logarithmic. The dashed line marks 126,976 images at 1,984 vs 62 updates.")


def ablations(rows):
    runs = [
        ("joint_mmd", "Joint · FIFO MMD", GREY), ("joint_fixed", "Joint · fixed λ", GREY),
        ("joint_ess30", "Joint · ESS 0.30", TEAL), ("panel_kale_025", "Panel · σ 0.25", BLUE),
        ("panel_kale_1", "Panel · σ 1.0", BLUE), ("panel_kale_2", "Panel · σ 2.0", BLUE),
        ("teacher25", "Teacher · 25 steps", GREY), ("four_step", "Public · 4 steps", GREY),
    ]
    values = {r["run"]: r for r in rows if r["hpsv2_1"] and int(r["step"]) in (0, 1984)}
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.9))
    fig.subplots_adjust(left=.235, right=.96, top=.735, bottom=.16, wspace=.23)
    metrics = [("hpsv2_1", "HPSv2.1", 4), ("image_reward", "ImageReward", 3), ("geneval", "GenEval", 3)]
    for ax, (key, label, decimals) in zip(axes, metrics):
        ax.set_title(label + "  ↑", color=INK, weight="bold", fontsize=12, pad=9)
        ax.set_ylim(7.6, -.6)
        ax.set_yticks(range(len(runs)), [r[1] for r in runs])
        ax.tick_params(length=0, pad=8, labelleft=ax is axes[0], labelsize=10)
        ax.grid(axis="x", color=GRID, lw=.8)
        for y in (2.5, 5.5):
            ax.axhline(y, color=GRID)
        for i, (name, _, color) in enumerate(runs):
            x = float(values[name][key])
            ax.scatter(x, i, color=color, s=46, zorder=3)
            ax.annotate(f"{x:.{decimals}f}", (x, i), xytext=(9, 0), textcoords="offset points",
                        va="center", color=color, weight="bold", fontsize=10)
        ax.margins(x=.12)
        left, right = ax.get_xlim()
        ax.set_xlim(left, right + .27 * (right - left))
        ax.locator_params(axis="x", nbins=3)
    save(fig, "ablations.png", "Preference and prompt following on the 512 px subset",
         "One-step runs use 126,976 gradient images. All panel rows target ESS 0.30. Reference models appear below.",
         "HPSv2.1 uses 800 prompts, ImageReward 100 and GenEval 553 × 1. One training seed. Higher scores are better.")


if __name__ == "__main__":
    (RESULT / "figures").mkdir(exist_ok=True)
    with (RESULT / "checkpoints.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    budget(rows)
    ablations(rows)
