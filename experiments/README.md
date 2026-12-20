# KALE-DV experiments

Start with the **FLUX.2 Base 4B panel**. Run one 3-update smoke job before the six K=64 jobs. A run is one independent initialization. Each job uses both GPUs. Split work by run ID across nodes sharing one filesystem. The launcher prints commands by default only when invoked with `plan`. The `train` action launches jobs sequentially.

## Install on Linux

From the root of this checkout, install a matching CUDA PyTorch and torchvision build first. Clone the pinned RDM source alongside this repository if needed. Its source supplies the three feature towers, GradCache, and pMF-H. The CPU test suite uses small fixtures.

```bash
python -m pip install -e . -r requirements.txt
git clone https://github.com/vita-epfl/RDM.git ../RDM
git -C ../RDM checkout 391e2749d8fa078ce3644be2ff9e5afe83ce7a61
export RDM_ROOT="$(cd ../RDM && pwd)"
export PYTHONPATH="$PWD/src:$RDM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s src/tests -v
export ROOT=/mnt/runs/kale/flux-v1
python experiments/run.py plan --root "$ROOT" --jobs p0
```

Use distinct roots for FLUX, SD3.5, ImageNet, and any change to data or optimizer settings. Keep downloaded weights, teacher images, logs and credentials outside the checkout. [Configuration](icml2027.yaml) sets two H100s, microbatch 4 per rank, LoRA r96/α192 for T2I, Inception/MAE/SigLIP2 and a global FIFO of 1024. Pass the same `--config` to prepare and run if overriding. The standard evaluation needs external scoring weights and environments described in [training.md](../docs/training.md#evaluate).

## 1. Get weights and reference data

The private 100k teacher bank and historical LoRA adapters are external. Choose **one** T2I route. Never combine generations from a new teacher with old reference statistics.

### A. Existing December mount

Set `RUNS` to the owner's mount. For a full inventory see [data locations](../data/README.md).

```bash
export RUNS=/mnt/original
export MANIFEST="$RUNS/artifacts/cache-index.jsonl"
export REF="$(cat "$RUNS/artifacts/full/REF.txt")"
export EVAL_POOL="$RUNS/artifacts/full/pool.pt"
export PANEL="$RUNS/panel_irdm/merge_12050245/ref/a8d5f76c6bf0a03e"
export SHARDS="$RUNS/panel_irdm/shards"
python experiments/prepare.py fd --root "$ROOT"
```

The trainer reads the panel's caption pool. The evaluator uses the separate joint pool. Check the saved shard precision against the intended run. If only the teacher manifest is available, keep `MANIFEST`, unset the other four variables and run the panel and FD commands below.

### B. Build a new teacher bank

The public fallback selects 100k unique training captions from [COCO 2017 annotations](https://images.cocodataset.org/annotations/annotations_trainval2017.zip) and checks the [archive SHA-256](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/coco_captions.txt). To supply custom captions, skip `coco` and pass `--prompts /path/to/captions.jsonl` to `teacher`, one object with a raw `caption` per line. This is a separate benchmark from the December bank.

```bash
unset PANEL SHARDS REF EVAL_POOL MANIFEST FD_STATS
python experiments/prepare.py download --root "$ROOT"
python experiments/prepare.py coco --root "$ROOT" --count 100000
python experiments/prepare.py teacher --root "$ROOT" --batch 4 --steps 25 --guidance 4
python experiments/prepare.py panel --root "$ROOT" --shard-count 8
python experiments/prepare.py fd --root "$ROOT"
```

The download stage warms the configured [FLUX model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) and [SigLIP2 text](https://huggingface.co/google/siglip2-so400m-patch16-256). Other towers, including DINOv2, load on first use. Teacher generation writes RGB PNGs and resumes missing images using per-row seeds. The panel command builds split metadata, encodes shards sequentially and merges scale-1 Nyström bundles. It writes a lightweight evaluation bank for panel checkpoints only. To audit external prompt overlap, pass `--external-prompts /data/geneval.jsonl /data/hpd.json` to `panel`. The split check rejects overlapping train prompts. The default holdout is 2500 per split. Keep at least as many train rows as landmarks. FD stats use only train image features.

## 2. Run the matched FLUX matrix

```bash
python experiments/run.py check --root "$ROOT" --jobs p0
python experiments/run.py train --root "$ROOT" --jobs flux_a30_k64_s0 --smoke
python experiments/run.py train --root "$ROOT" --jobs p0
python experiments/run.py train --root "$ROOT" --jobs efficiency --resume
python experiments/run.py train --root "$ROOT" --jobs ess --resume
```

`--smoke` uses a separate output tree and short FD prefill. It still loads actual weights and uses the requested rollout. The CPU tests do not download models. `--resume` skips completed jobs and restores unfinished jobs from `last.pt` and per-rank optimizer shards. Preserve optimizer shards, paths and GPU count. A stale lock after a killed launcher must be checked against its host and PID before manual removal. For jobs in two groups the same run ID is reused. With no `--resume`, a nonempty job directory is rejected. `check --jobs all` requires the replay source to exist first.

| Group | Runs | Update budget |
|---|---|---|
| p0 | a30, fifo, fresh, a10, a70, fd at K=64 | 992 each |
| efficiency | fresh, fd, fifo, a30 at K=64, 512 and 2048 | 992, 124 and 31 respectively |
| ess | a10, a30, a70, fix01, fix1, fix10 on seed 0, then a30 and replay on seed 2 | 992 each |

There are 19 distinct FLUX jobs across these groups. Run only one method or a comma-separated list with `--jobs flux_fifo_k64_s0,flux_fresh_k64_s0`. Use `plan` to print every ID. Each production job attempts 63,488 gradient images. Record skips separately. Checkpoints are saved every 248, 31 or 8 steps and always at the final step. Seed 2 avoids overlap with seed 0 under the two-rank `seed + rank` sampler.

- **Fresh** uses the iRDM objective on Base LoRA. Its GradCache includes two generator passes. The released four-step, full-transformer recipe is a different experiment.
- **FIFO MMD** uses a uniform teacher. **KALE-DV** fits teacher weights using the same FIFO. At K=2048, the original rank-major gather retains the final 1024 examples for the next fit, all from rank 1. The current gradient uses all 2048. Set `balanced_fifo: true` in a separate configuration and output root to keep equal tails from both ranks. For a capacity control, set `capacity: 2048` for both FIFO methods.
- **FD** is an image-only EMA Fréchet baseline implemented here. It uses global GradCache features, population moments in FP64, diagonal ridge 1e-6, 10k no-grad warm-start examples, and retention `0.999 ** (K / 8)` per successful rollout. This matches the memory horizon in images. It applies a single EMA update per global rollout and self-normalizes each encoder. The historical private microstep recipe has not been reproduced. Report the distinction between marginal FD and joint image-text kernels.
- **Fixed** calibrates each encoder once on its initial FIFO MMD witness, multiplies by 0.1, 1 or 10, and keeps the result. Compare all three at the same final step. Select B1 by validation FD. To run extra factors, change `--fixed-factor` and `--out` in a printed command.
- **Replay** requires the complete seed-0 adaptive 0.30 trace including prefill. Fit 0 drives update 1. Fit 992 is recorded for cost parity. Fit a new critic on the new history using each recorded λ. The replay file hash is checked on resume. Schedules with skipped updates, gaps or wrong encoders are rejected. Compare replay with adaptive at **the same seed 2**. The target is calibrated on the previous accepted witness. Plot achieved ESS separately. Check solver failures before interpreting either curve.

## 3. Score and report

```bash
python experiments/run.py eval --root "$ROOT" --jobs all \
  --geneval /data/geneval-dev.jsonl --geneval-root /opt/GenEval --detector /models/detector \
  --detector-python /opt/detector/bin/python --hpd /data/hpd.json --reward-python /opt/reward/bin/python
python experiments/report.py --root "$ROOT"
```

For FD-DINOv2 and KID only, omit the six external flags. The official prompt scorers run at the final milestone. Supply an audited disjoint dev list for validation. Use `--split test` on selected jobs only, with the official list and four images per prompt. Keep that split separate in the report. `--final-only` scores a single checkpoint. The public [GenEval](https://github.com/djghosh13/geneval), [HPDv2](https://github.com/tgxs002/HPSv2) and [ImageReward](https://github.com/THUDM/ImageReward) dependencies are separate from the training install.

Reports are under `$ROOT/runs/reports/val`. They include the 12-row efficiency and 9-row Table 4 CSVs, per-checkpoint scores, ESS traces, per-encoder curves, time and memory by K, FD by GPU-hours and FD by update. Missing results stay blank. Check the logs for setup peaks, both rank peaks, sample hashes, rejected fits and optimizer skips. GPU-hours include initialization, prefill and checkpoint writes through each saved step, excluding offline preparation and eval. Per-step wall time excludes metric collection and saving. Generation and encoding are nested in forward/backward. ESS calibration is nested in critic time. Do not sum nested times or maxima across ranks. Use the common final image budget and report all seeds and methods, including losses at unfavorable checkpoints.

## 4. Transfer pilots

Use fresh paths and unset all mount overrides. These are three-way K=64 pilot comparisons. The T2I backbone and class-balanced ImageNet subset below are configurable engineering defaults.

### SD3.5

Obtain access to the gated [SD3.5 Medium model](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) in the training environment. The student takes one Euler jump from σ=1, uses SD3 prompt conditioning and the SD3 VAE shift/scale. No FLUX latents are reused. Inspect decoded samples before scaling up.

```bash
unset PANEL SHARDS REF EVAL_POOL MANIFEST FD_STATS
export SD=/mnt/runs/kale/sd35-v1
python experiments/prepare.py download --domain sd35 --root "$SD"
python experiments/prepare.py teacher --domain sd35 --root "$SD" --prompts "$ROOT/coco.jsonl" --guidance 4.5
python experiments/prepare.py panel --domain sd35 --root "$SD"
python experiments/run.py train --domain sd35 --root "$SD" --jobs sd35_a30_k64_s0 --smoke
python experiments/run.py train --domain sd35 --root "$SD" --jobs all
python experiments/run.py eval --domain sd35 --root "$SD" --jobs all
python experiments/report.py --domain sd35 --root "$SD"
```

Replace the prompts path with your own captions or run the COCO stage in the SD root if using route A. Supply the same prompt-scoring flags as FLUX for GenEval and preference scores.

### ImageNet-256

Use an authorized [ImageNet](https://www.image-net.org/download.php) train/val installation. Training consumes 1000 sorted synset folders with 64 images sampled per class by default. Save the exact selected list. This reduces the projected FP64 teacher matrix from about 39 GiB to 1.95 GiB per encoder. All three losses use the same subset, 4096 landmarks, equal encoder weights, one-step CFG 7 pMF-H and 1024 updates. Full matrices are resident. Do not request the full bank without sizing host and GPU memory.

```bash
unset PANEL SHARDS REF EVAL_POOL MANIFEST FD_STATS PMFH_INIT
export IM=/mnt/runs/kale/imagenet-v1
python experiments/prepare.py download --domain imagenet --root "$IM"
python experiments/prepare.py panel --domain imagenet --root "$IM" --train /data/imagenet/train --per-class 64
python experiments/run.py train --domain imagenet --root "$IM" --jobs imagenet_a30_k64_s0 --smoke
python experiments/run.py train --domain imagenet --root "$IM" --jobs all
# Prepare the 14-encoder eval banks in the pinned RDM checkout if missing.
(cd "$RDM_ROOT" && IMAGENET_TRAIN=/data/imagenet/train IMAGENET_VAL=/data/imagenet/val bash scripts/run_refprep.sh)
python experiments/run.py eval --domain imagenet --root "$IM" --jobs all --banks "$RDM_ROOT/data/fid_stats"
python experiments/report.py --domain imagenet --root "$IM"
```

Download uses [FD-Loss](https://huggingface.co/jjiaweiyang/FD-Loss) `checkpoints/post-trained/pMF-H_FD-SIM.pth` and records its SHA-256. The [iRDM 4k endpoint](https://huggingface.co/Lanl11/pMF-H-FDSIM-imagenet256-sigma07-4k) is **evaluation only**. Keep it in a different folder. Use the [RDM instructions](https://github.com/vita-epfl/RDM/blob/391e2749d8fa078ce3644be2ff9e5afe83ce7a61/docs/evaluating_released_checkpoints.md) for additional encoder dependencies and real eval banks. ImageNet scoring reports SW over 14 encoders and the original four held out, MMDr14, and PickScore mean and paired win rate against initial weights. It holds generated images in host memory and loads one tower at a time.

## Validation boundary

CPU fixtures check gradients, paired sample streams, resume, fixed/replay indexing, job arithmetic and report generation. Before scheduling full runs, verify CUDA memory, model loading, actual cache hashes, conditioning, and evaluator output with the site-specific weights. A dry plan or a smoke run is not a quality measurement.
