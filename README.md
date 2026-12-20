# KALE-DV on FLUX.2 klein

**[Experiment guide](experiments/README.md)** · [19-run FLUX plan and transfer pilots](experiments/run.py) · [Configuration](experiments/icml2027.yaml) · [Cost and quality reports](experiments/report.py)

Can a one-step generator learn from a large set of cached teacher images while rendering only 64 fresh images per update? We fit a kernel critic to a rolling history of 1,024 generated image–caption pairs, then backpropagate through a fresh batch. The student is FLUX.2 klein base 4B with a rank-96 LoRA adapter.

[Results](result/README.md) · [TensorBoard in Colab](https://colab.research.google.com/github/Bangchis/flux2-klein-kale-dv/blob/main/src/scripts/tensorboard.ipynb) · [Analysis](docs/analysis.md) · [Training and evaluation](docs/training.md) · [Data locations](data/README.md)

## Motivation

Matching images alone misses a student that swaps the outputs of “a cat” and “a dog”. We compare paired image and text features. The question is whether a critic that reweights teacher examples can improve on a uniform-weight MMD witness under the same sampling budget.

As the student changes, a fixed temperature can produce nearly uniform weights. KALE-DV sets the temperature from the previous witness to target an effective sample size (ESS) fraction. This lets us study how the concentration of teacher weights affects learning. The method draws on the connection between KL and MMD in [KALE Flow](https://arxiv.org/abs/2106.08929). We use a [regularized Donsker–Varadhan objective](docs/analysis.md#what-the-controller-measures).

## December 2026 experiments

On the joint kernel, changing FIFO MMD to KALE-DV with target ESS 0.30 raised HPSv2.1 from **0.2819 to 0.2922** and GenEval from **0.725 to 0.774**. Both runs used 1,984 updates of 64 images. These are single-seed, 512 px subset scores.

![Preference and prompt-following scores across FIFO controls, bandwidths and references](result/figures/ablations.png)

On three per-encoder kernels, the best validation FD-DINOv2 was **187** after 126,976 gradient images and 10.99 H100 GPU-hours. The iRDM loss used larger rollouts and fewer updates. The comparison below measures the two training recipes together. The four-step public model leads all six subset scores. [Checkpoint data](result/checkpoints.csv) · [Protocol and missing controls](docs/analysis.md)

![DINOv2 FD by gradient images for two different rollout sizes](result/figures/budget.png)

## Code map

| Directory | Contents |
| --- | --- |
| [data/](data/) | External cache layout, reference IDs, example manifest |
| [src/](src/) | [Student and sampling](src/kale_dv/models/), [data preparation](src/kale_dv/data/), [training](src/kale_dv/train/), [evaluation](src/kale_dv/eval/), [tests](src/tests/), [scripts](src/scripts/) |
| [docs/](docs/) | [Training guide](docs/training.md), [experiment record](docs/experiments.md), [interpretation](docs/analysis.md) |
| [result/](result/) | Checkpoint scores, training diagnostics, figures and TensorBoard instructions |

## Quick start

From the repository root, install the package in editable mode. The full CPU tests use the pinned RDM checkout and small fixtures.

```bash
python -m pip install -e . torch numpy Pillow safetensors PyYAML matplotlib
git clone https://github.com/vita-epfl/RDM.git ../RDM
git -C ../RDM checkout 391e2749d8fa078ce3644be2ff9e5afe83ce7a61
export PYTHONPATH="$(cd ../RDM && pwd)${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s src/tests -v
python -m kale_dv.train.irdm --help
```

The figures and TensorBoard snapshot only need the [published CSV files](result/README.md). Full training requires the external teacher cache and GPU dependencies described in the [training guide](docs/training.md).
