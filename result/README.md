# Experiment results • 6 December 2026

[Open the TensorBoard notebook in Colab](https://colab.research.google.com/github/Bangchis/flux2-klein-kale-dv/blob/main/src/scripts/tensorboard.ipynb) · [Checkpoint CSV](checkpoints.csv) · [Training CSV](training.csv) · [Run directory map](../docs/experiments.md)

These are rounded observations transcribed from sections 4.2 and 4.3 of the 6 December handoff. The archive contained code and written summaries. The original event streams, per-prompt scores, images, weights and test-set results stayed with the compute provider. Empty cells mean unavailable. The three reference rows use step zero for display.

## Which result to use

| Configuration | Val FD ↓ | HPSv2.1 ↑ | HPSv3 ↑ | ImageReward ↑ | GenEval ↑ | DPG ↑ | PickScore ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial student | 2412 | .0796 | −9.75 | −2.27 | .006 | 7.8 | 17.87 |
| Joint FIFO MMD | — | .2819 | 9.90 | .607 | .725 | 83.9 | 21.69 |
| Joint fixed λ | 207 | .2830 | 9.82 | .675 | .769 | 83.4 | 21.72 |
| Joint ESS .30 | 196 | .2922 | 10.56 | .758 | .774 | 84.1 | 21.99 |
| Panel ESS .30, σ ×0.25 | 197 | .2781 | 8.99 | .603 | .736 | 82.2 | 21.54 |
| Panel ESS .30, σ ×1 | 187 | .2937 | 10.68 | .717 | .753 | 84.4 | 21.89 |
| Panel ESS .30, σ ×2 | 190 | .2912 | 10.36 | .750 | .753 | 84.2 | 21.83 |
| Panel iRDM loss, σ ×1, step 62 | 1860 | .0967 | −8.66 | −2.18 | .055 | 13.6 | 18.00 |
| Panel iRDM loss, σ ×1, step 310 | 243.5 | — | — | — | — | — | — |
| Teacher, 25 steps | — | .2848 | 9.99 | .803 | .739 | 86.0 | 21.91 |
| Public klein, 4 steps | 205.6 | .3023 | 10.95 | .882 | .836 | 86.8 | 22.44 |

All trained rows above used seed 0 and 126,976 gradient images except iRDM at step 310 (634,880). The CSV includes intermediate checkpoints and the other iRDM variants. [Analysis and comparison limits](../docs/analysis.md)

![Validation FD against gradient image count](figures/budget.png)

![Joint-kernel ablation and bandwidth sweep](figures/ablations.png)

## Reading the files

- **Validation FD** uses DINOv2 ViT-B/14 at 224 px on 2,500 generated and 2,500 cached teacher images, paired by prompt. The separate teacher half-split FD of 379.2 uses 1,250 images per side. Its sample size differs from the plotted runs.
- **Subset scores** use 512 px images and seed 42 plus the global image index. HPSv2.1 and auxiliary PickScore use 800 prompts, HPSv3 1,200, ImageReward 100 × 1, GenEval 553 × 1, DPG 267 prompts with four quadrants each. Compare within this protocol. Full benchmark claims require the corresponding standard sampling and scoring.
- **Training** records sparse fixed-λ ESS fractions, adaptive λ observations and raw iRDM kernel losses. The initial adaptive λ is assigned to the first update. The handoff describes ESS near .30 without individual readings, so only the temperature is populated for that series. Compare raw loss within one bandwidth.
- **Cost** is reported in cumulative GPU-hours for the stated GPU family. Gradient images count the examples entering backpropagation. Prefill, GradCache replay and reference preparation have different costs. A blank cost stays unknown.

## Reproduce the plots and inspect TensorBoard

```bash
python -m pip install matplotlib tensorboard torch
python src/scripts/plot_results.py
python src/scripts/tensorboard_snapshot.py
tensorboard --logdir result/tensorboard/handoff-20261206
```

In the notebook, run both cells. For the aggregate export, set **Smoothing** to **0** and the horizontal axis to **Step**. One unit is one gradient image. Wall time reflects export time. Lines between sparse points are only visual guides.

For new jobs use `--tensorboard result/tensorboard/live/<run>`. The two trainers log optimizer steps with `train/*` tags. The RunAI evaluation wrappers add `eval/*` to matching run directories. Use a separate log directory for live training because the axes differ. Raw events, checkpoints and generated images stay outside Git. TensorBoard.dev closed in January 2024. [TensorBoard sharing options](https://tensorboard.dev/)
