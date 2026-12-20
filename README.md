# KALE-Matching: Data-Efficient Training for One-Step Visual Generation

> Train a one-step image generator using a history of 1,024 student samples while backpropagating through just 64 fresh images per update.

**[Run the matched batch-size comparison](experiments/README.md)** · [Experiment launcher](experiments/run.py) · [Configuration](experiments/icml2027.yaml) · [Reports](experiments/report.py)

## Highlights

- Reuse cached teacher images and captions without running the teacher during training.
- Match each image with its caption so that swapping two prompts can change the training signal.
- Control how much weight the critic gives individual teacher examples through a target effective sample size (ESS).
- Compare a single joint critic with a panel of critics, one per image encoder.

## Overview

How much can a generator learn when rendering new images is expensive? KALE-Matching uses a rolling history of generated images to estimate where the student differs from the teacher. A kernel critic scores each fresh batch, and the student learns from those scores. After each update, the trainer saves the batch’s features, drops the oldest entries and refits the critic.

The current implementation trains **FLUX.2 klein 4B** with LoRA. The [theory and pseudocode](docs/theory.md) explain how the critic works. The [experiment report](docs/experiments.md) compares KALE-Matching with FIFO MMD and the iRDM loss, including [quality and compute costs](docs/experiments.md#4-training-efficiency).

## Usage

After [installation](#installation), try this four-point example on CPU. It shows why nearly uniform teacher weights can still give the student a different update direction from MMD.

```bash
python src/scripts/check_ess.py
```

The ESS fraction is about 0.99994, yet the two feature gradients have a cosine similarity of only 0.58. See the [gradient analysis](docs/experiments.md#52-gradient-checks) for details.

To recreate the experiment figures in `docs/figures/` from the published tables, run

```bash
python src/scripts/plot_results.py
```

Both examples work without a GPU, teacher cache or model weights.

### Train on two GPUs

For the [three-encoder panel](docs/experiments.md#12-objectives-and-kernel-configurations), set `PANEL` to the [reference directory](src/kale_matching/data/panel_reference.py) built with `--sigma-scale 1.0` and `SHARDS` to the matching [teacher feature shards](src/kale_matching/data/encode_panel.py). The original teacher cache and checkpoints are stored externally.

```bash
torchrun --standalone --nproc-per-node=2 --module kale_matching.train.irdm \
  --reference "$PANEL" --shards "$SHARDS" --out runs/panel_kale_1/run \
  --lora --encoders inception mae siglip2 --loss kale --target-ess 0.30 \
  --capacity 1024 --rollout 64 --microbatch 4 --steps 1984 --save-every 248
```

## Installation

Use **Python 3.10 or later**. From the repository root, install the package and the dependencies for both CPU examples.

```bash
python -m pip install . torch matplotlib
```

For GPU training, use CUDA-compatible builds of PyTorch and torchvision. Install the [training dependencies](requirements.txt) and the pinned [RDM implementation](https://github.com/vita-epfl/RDM/tree/391e2749d8fa078ce3644be2ff9e5afe83ce7a61) with Git available on your system.

```bash
python -m pip install . -r requirements.txt \
  "irdm @ git+https://github.com/vita-epfl/RDM.git@391e2749d8fa078ce3644be2ff9e5afe83ce7a61"
```
