"""Matched FLUX validation curves for the three training batch sizes in section 4."""
import math

from run import BATCHES, CHART_ENCODERS, CHART_FIFO, CHART_IMAGES, CHART_SETTINGS, METHODS, chart_grid


BUDGETS = (CHART_IMAGES, CHART_IMAGES // 2)
HISTORICAL = {"panel_irdm_1": "fresh", "panel_kale_1": "a30"}


def recipe_key(job, config, setup):
    """Exclude other studies even if someone has copied or renamed a run directory."""
    required = dict(**CHART_SETTINGS, lora=True, timestep=999, text_len=512, prompts=92500,
                    steps=CHART_IMAGES // job.k, battery_bf16=True)
    if job.tag == "a30":
        required.update(**CHART_FIFO, target_ess=.30)
    if (sorted(config["encoders"]) != sorted(CHART_ENCODERS)
            or config.get("backbone", "flux") != "flux"
            or any(config.get(k) != v for k, v in required.items())):
        raise ValueError(f"Wrong batch study recipe in {job.name}")
    return (config["reference"], config["encoders"], setup["train_row_hash"],
            setup["panel_manifest_hash"], setup["gpu"])


def evaluation_key(metrics):
    fd = metrics["scores"]["fd_dinov2"]
    if (metrics["n_eval"] != 2500 or fd["n_images"] != 2500 or not math.isfinite(fd["value"])
            or fd["value"] < 0 or metrics["split"] != "val" or metrics["seed"] != 0):
        raise ValueError("Expected finite validation FD-DINOv2 on 2,500 images, seed 0")
    return metrics["artifact_id"], metrics["manifest_hash"], metrics["split_hash"]


def historical_points():
    # Use the same source as the repository's plots. No repeated constants for observed scores.
    from scripts.experiment_tables import table
    result = {}
    for row in table("checkpoints"):
        if row["run"] not in HISTORICAL or not row["fd_dinov2"]:
            continue
        images = int(row["gradient_images"])
        if images not in BUDGETS:
            continue
        k = int(row["batch"])
        key = (images, HISTORICAL[row["run"]], k)
        if int(row["step"]) * k != images or key in result or k not in BATCHES:
            raise ValueError(f"Inconsistent Table 6 observation {key}")
        result[key] = (float(row["fd_dinov2"]), row["gpu_hours"], row["run"])
    return result


def matched_rows(summary, points, use_table6=False):
    by_id = {j.name: j for j in chart_grid()}
    observations = {}
    for pt in points:
        j = by_id[pt["run"]]
        key = (pt["step"] * j.k, j.tag, j.k)
        if key in observations:
            raise ValueError(f"Repeated FD at {key}")
        observations[key] = (pt["fd_dinov2"], pt["gpu_hours"], j.name)
    history = {}
    if use_table6:
        # Published IDs from the December handoff. A rebuilt COCO cache is a separate study.
        for row in summary:
            if "artifact_id" in row and (not row["artifact_id"].startswith("c487e98f")
                                         or row["panel_id"] != "a8d5f76c6bf0a03e" or "H100" not in row["gpu"]):
                raise ValueError("Only the original December evaluation bank, panel and H100s can use Table 6")
        history = historical_points()
    rows, pairs = [], []
    for budget in BUDGETS:
        for k in BATCHES:
            pair = dict(gradient_images=budget, batch=k, steps=budget // k)
            for tag, label in METHODS.items():
                key = (budget, tag, k)
                source = "measured" if key in observations else "Table 6" if key in history else "pending"
                fd, hours, run = observations.get(key, history.get(key, (None, None, "")))
                rows.append(dict(gradient_images=budget, batch=k, steps=budget // k, method=label,
                                 val_fd_dinov2=fd, source=source, run=run, gpu_hours=hours))
                pair[label] = fd
                pair[label + "_source"] = source
            pair["kale_minus_irdm"] = None
            if pair["iRDM"] is not None and pair["KALE-Matching"] is not None:
                pair["kale_minus_irdm"] = pair["KALE-Matching"] - pair["iRDM"]
            pairs.append(pair)
    return rows, pairs


def plot_batch(dest, rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter

    for budget in BUDGETS:
        subset = [r for r in rows if r["gradient_images"] == budget]
        stem = "fd_vs_batch" if budget == CHART_IMAGES else f"fd_vs_batch_{budget}"
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        fig.subplots_adjust(left=.14, bottom=.23, right=.94, top=.8)
        fig.text(.12, .925, "Validation FD by training batch size", fontsize=15, weight="bold")
        fig.text(.12, .858, f"FLUX.2 klein 4B    /    Panel 1×    /    {budget:,} gradient images",
                 color="#475569", fontsize=10)
        for label, colour, marker in (("iRDM", "#b45309", "s"), ("KALE-Matching", "#0369a1", "o")):
            line = [r for r in subset if r["method"] == label]
            # NaN breaks the line at a missing batch size. Historical markers stay open.
            y = [r["val_fd_dinov2"] if r["val_fd_dinov2"] is not None else math.nan for r in line]
            ax.plot(BATCHES, y, lw=2, color=colour, label=label)
            for r, v in zip(line, y):
                if not math.isfinite(v):
                    continue
                ax.plot(r["batch"], v, marker=marker, ms=8, mec=colour, mew=1.8,
                        mfc="white" if r["source"] == "Table 6" else colour, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(BATCHES, [f"{k:,}\n{budget // k:,} updates" for k in BATCHES])
        ax.set_xlim(48, 2750)
        ax.set_ylabel("FD-DINOv2 (lower is better)")
        ax.set_xlabel("Global training batch size", labelpad=6)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.2f}".rstrip("0").rstrip(".")))
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        n = sum(r["val_fd_dinov2"] is not None for r in subset)
        if not n:
            ax.set_yticks([])
            ax.text(.5, .5, "Awaiting validation results", ha="center", transform=ax.transAxes)
        ax.legend(frameon=False, loc="best", fontsize=9)
        note = f"{n}/6 observations   ·   training seed 0"
        if any(r["source"] == "Table 6" for r in subset):
            note += "   ·   open markers = historical Table 6"
        fig.text(.12, .032, note, color="#475569", fontsize=9)
        for fmt in ("png", "pdf"):
            fig.savefig(dest / f"{stem}.{fmt}", dpi=200, facecolor="white")
        plt.close(fig)
