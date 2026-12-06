# Training and evaluation

Run from the repository root in Bash. The Python package lives under `src`. Use `python -m pip install -e .` once or put `$PWD/src` on `PYTHONPATH`. The two entry points share the student, sampler, DV solver and checkpoint evaluation.

| Entry point | Experiment |
| --- | --- |
| [kale_dv.train](../src/kale_dv/train/loop.py) | Single joint feature, fixed λ, ESS-controlled KALE-DV or FIFO MMD |
| [kale_dv.train.irdm](../src/kale_dv/train/irdm.py) | Per-encoder joint features, fresh iRDM loss or FIFO KALE-DV/MMD |
| [kale_dv.eval](../src/kale_dv/eval/panel.py) | Shared held-out FD/KID and optional prompt tests |

## Environment

The handoff reports PyTorch 2.9 and Diffusers 0.38. Install matching CUDA builds of PyTorch and torchvision for the target host. The [CPU smoke tests](../README.md#quick-start) only need the small dependency set listed there.

```bash
python -m pip install -e . -r requirements.txt
# Reuse these checkouts if they are already on the host.
git clone https://github.com/vita-epfl/RDM.git ../RDM
git -C ../RDM checkout 391e2749d8fa078ce3644be2ff9e5afe83ce7a61
export RDM_ROOT="$(cd ../RDM && pwd)"
export PYTHONPATH="$PWD/src:$RDM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
git clone https://github.com/Jiawei-Yang/FD-Loss.git ../FD-Loss
git -C ../FD-Loss checkout 5c03b8112fec8b9432631e4ce053c0d918cc24bc
export FD_LOSS_ROOT="$(cd ../FD-Loss && pwd)"
```

The joint reference uses FD-Loss image towers. The original ten-encoder panel preparation also needs DreamSim and the pretrained assets listed in [RDM](https://github.com/vita-epfl/RDM). Use the provider's compatible DreamSim environment or install it with its dependencies. A prepared three-encoder run reads only the requested bundles.

The model hub downloads the [base student](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), [public four-step model](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) and [SigLIP2 text weights](https://huggingface.co/google/siglip2-so400m-patch16-256). FLUX, its text encoder, VAE and the three feature towers share each training GPU. Rank zero additionally holds the FP64 reference matrix (about 2.82 GiB at 92,500 × 4,096). Lower `--microbatch` to reduce activation memory.

## Prepare the cache

If you have the December mount, use [data/README.md](../data/README.md) to resolve the files. These variables are reused below.

```bash
export RUNS=/path/to/mounted/runs
export MANIFEST="$RUNS/artifacts/cache-index.jsonl"
A="$RUNS/artifacts/full"
REF=$(cat "$A/REF.txt")
SHARDS="$RUNS/panel_irdm/shards"
PANEL="$RUNS/panel_irdm/merge_12050245/ref/a8d5f76c6bf0a03e"
```

For a new cache, set `RUNS`, `MANIFEST`, `A` and `SHARDS` as above, then build the artifacts. Replace the shard keys and layout with those in your own files. Relative paths in the manifest resolve from its parent. For safetensors, pass `--glob '*.safetensors'` and `--captions /path/to/captions.jsonl` in sorted-shard row order. The caption key then refers to the JSONL field.

| Layout | Tensor per row |
| --- | --- |
| `flux_tokens` | Normalized raster-order [H×W, 128] tokens |
| `flux_grid` | Normalized [128, H, W] patch grid |
| `vae_latent` | Unpacked [32, 2H, 2W] latents for the decoder |
| `rgb_uint8` / `rgb01` | CHW RGB bytes or floating-point RGB in [0,1] |

```bash
python -m kale_dv.data.index_cache --shards /path/to/teacher-shards --caption-key captions \
  --image-key endpoints --layout flux_tokens --out "$MANIFEST"
python -m kale_dv.data.prepare --manifest "$MANIFEST" --out "$A" \
  --external-prompts /path/to/geneval.jsonl /path/to/hpd.json
REF="$A/REPLACE_WITH_PRINTED_HASH/reference.pt"
echo "$REF" > "$A/REF.txt"
python -m kale_dv.data.check_features conditioning --reference "$REF" --out "$A/text-check.json"
python -m kale_dv.data.check_features precision --reference "$REF" --out "$A/precision.json"
python -m kale_dv.data.pool --reference "$REF" --out "$A/pool.pt"
```

Check the external prompt count in `split.json`, the shuffled-caption statistic at the intended FIFO capacity and both feature and LoRA-gradient cosine before changing encoder precision. Each diagnostic writes its JSON and returns a nonzero exit status if its check fails. The original study kept FP32 joint towers and text weight 1. A text-weight change requires a new bank. For the original runs, the one-step coefficient was 1.0 in both the gradient check and pool.

## Per-encoder trainer

Skip extraction if `PANEL` and `SHARDS` already exist. To build eight shards, run each rank once, sequentially or on separate GPUs. The merge reuses the train split. Each `--sigma-scale` creates a different bundle directory.

```bash
for rank in {0..7}; do
  python -m kale_dv.data.encode_panel --manifest "$MANIFEST" --out "$SHARDS" \
    --rank "$rank" --world 8 --batch 32
done
python -m kale_dv.data.panel_reference --manifest "$MANIFEST" --split "$(dirname "$REF")/split.json" \
  --shards "$SHARDS" --out "$RUNS/panel_irdm/new/ref" --sigma-scale 1.0
PANEL="$RUNS/panel_irdm/new/ref/REPLACE_WITH_PRINTED_ID"
```

The reported LoRA recipe uses a frozen base transformer with rank 96, time 999 and context 512. Without `--lora` the trainer loads the four-step model for a full transformer update, time 1,000 and context 48. The optional full mode requires much more memory.

```bash
panel=(torchrun --standalone --nproc-per-node=2 --module kale_dv.train.irdm
       --reference "$PANEL" --lora --encoders inception mae siglip2 --microbatch 4 --seed 0)
fifo=(--shards "$SHARDS" --capacity 1024 --rollout 64 --steps 1984 --save-every 248)

# Reported KALE-DV recipe
"${panel[@]}" "${fifo[@]}" --loss kale --target-ess 0.3 --max-iter 1000 \
  --out result/runs/panel_kale_1/run --tensorboard result/tensorboard/live/panel_kale_1

# Matched FIFO MMD ablation to run
"${panel[@]}" "${fifo[@]}" --loss mmd \
  --out result/runs/panel_mmd_1/run --tensorboard result/tensorboard/live/panel_mmd_1

# Fresh-rollout iRDM loss. Step 62 matches the KALE gradient-image budget.
"${panel[@]}" --loss irdm --rollout 2048 --steps 310 --save-every 2 \
  --out result/runs/panel_irdm_1/run --tensorboard result/tensorboard/live/panel_irdm_1
```

These are independent launches. The examples use microbatch 4 for both recipes. Verify the exact microbatch against the provider's saved `config.json` for each historical run. For the large-rollout loss, every second step saves an evaluation checkpoint. Set a larger interval if the evaluation grid permits. The training loss is self-normalized, so inspect `raw/<encoder>` and validation scores.

The per-encoder trainer shards the AdamW optimizer across ranks. To resume, keep the world size, paths, flags and optimizer shards, add `--resume`, and optionally increase `--steps`. The checkpoint includes the history and critic for FIFO jobs. The controller uses the previous accepted witness. Check `ess_frac/<encoder>` and `critic_solve_failed/<encoder>` on each refit.

## Joint-kernel trainer

```bash
python -m kale_dv.train.study --reference "$REF" --pool "$A/pool.pt" --out "$A/study"
```

The pool contains 24,576 forward-only samples. Each combination of FIFO capacity (1,024 / 4,096 / 8,192) and lambda gets two disjoint fake buffers and five reference null draws. The reference artifact fixes the RBF bandwidth on joint features. The study uses one fixed MMD witness scale for the lambda grid and ranks each witness separately on 5,000 unused fakes and the dev teachers. Among rows with both correlations at least 0.8, it takes the smallest lambda and then the smallest capacity. If none qualify it flags the row maximizing the weaker correlation. An infinite-lambda selection is labeled MMD in every output.

Review `$A/study/study.csv` and `study.json` before launching. For the original configuration, the selected λ is .00495 and capacity is 1,024.

```bash
torchrun --standalone --nproc-per-node=4 --module kale_dv.train --arm kale \
  --reference "$REF" --pool "$A/pool.pt" --study "$A/study/study.json" \
  --target-ess 0.3 --out result/runs/joint_ess30/run --tensorboard result/tensorboard/live/joint_ess30
```

Omit `--target-ess` for the fixed study choice. For FIFO MMD, omit it and use `--arm mmd` with fresh output and event directories. `--reference-mode matched` is a separate MMD ablation that restricts the teacher mean to the buffered prompt indices. To resume the joint trainer, repeat the same command with `--resume` and the original step budget.

`metrics.jsonl` stores the achieved ESS, λ, solver failures, parameter update ratio, drift bound and GPU-hours. Adaptive runs log the study's fixed-λ null as `study_null_J` and `study_null_ess`. Historical adaptive logs used the unqualified field names. They cannot estimate the null for each changing λ. A failed solve retains the last accepted witness. The joint trainer saves evaluation adapters at 25/50/75/100% and a resumable `last.pt`.

## Evaluate

Use identical prompt splits and seeds across arms. The shared evaluation harness uses the joint bank and its step-zero pool even when the training checkpoint came from the panel trainer. For fast validation use `--bootstrap 0`. The following example stores PNGs, DINOv2 features and metrics by cache key.

```bash
evaluate=(python -m kale_dv.eval --reference "$REF" --pool "$A/pool.pt" --manifest "$MANIFEST"
          --out result/eval --seed 0)
for ckpt in teacher25 four-step initial result/runs/panel_kale_1/run/step-001984.pt; do
  "${evaluate[@]}" --checkpoint "$ckpt" --split val --bootstrap 0
done
python -m kale_dv.eval.collect result/eval/*/metrics.json --out result/eval/comparison.csv
```

The teacher row records a disjoint half-split comparison. Select a checkpoint on val FD-DINOv2. Score that checkpoint once with `--split test`. For paired differences, pass `--compare` with the other rows' `dinov2.pt` files on the identical split, seed and prompts. The default is 10,000 paired prompt resamples. This can be expensive.

Optional flags extend the same command. Supply the same flags for rows being paired.

- `--diversity` measures across-seed DINOv2 cosine distance for 50 prompts × 8 seeds. The teacher row generates the 25-step samples for this metric.
- `--geneval prompts.jsonl --geneval-root /path/to/geneval --detector /path/to/weights --detector-python /path/to/python` runs the official detector in its own environment. Supply the official task list for test (four samples per prompt) and a disjoint dev list for val (one sample). [GenEval setup and weights](https://github.com/djghosh13/geneval)
- `--hpd hpd.json --reward-python /path/to/python` uses a JSON object with the four HPDv2 category names as keys and raw prompt lists as values. It draws disjoint sets of 100 per category for val and test. Install HPSv2, ImageReward and Transformers in the scoring environment. All three scorers read the same PNGs. PickScore is reported as its raw image–prompt logit. [HPSv2](https://github.com/tgxs002/HPSv2) · [ImageReward](https://github.com/THUDM/ImageReward) · [PickScore](https://huggingface.co/yuvalkirstain/PickScore_v1)

## RunAI wrappers

The [launchers](../src/scripts/runai/) use `RUNS` as the storage root. They expect the checkout and datasets mounted at the same absolute paths on the submitting host and in the container. Supply `RUNAI_PROJECT` and `RUNAI_IMAGE` from the local site, choose the CLI via `RUNAI` if necessary and configure the active cluster using the provider's tools. Set `PY`, `RDM_ROOT`, `FD_LOSS_ROOT`, model caches and `TB_ROOT` as needed. Site-specific flags such as volume mounts can follow the job type.

```bash
S=src/scripts/runai
IRDM_REF="$PANEL" IRDM_GPUS=2 IRDM_MICRO=4 IRDM_TAG=panel-ess30- \
  IRDM_ARGS="--loss kale --lora --target-ess 0.3 --encoders inception mae siglip2 --shards $SHARDS --rollout 64 --steps 1984 --save-every 248" \
  bash "$S/submit.sh" irdm
```

This prints the command. Place `--submit` immediately after the job type to submit it. Choose from `smoke`, `kale`, `irdm`, `eval`, `official`, `panel` and `panelmerge`. The wrappers expect simple paths without whitespace. The panel merge wrapper expects eight shards. The joint wrapper prepares an unchecked split if no existing reference is found, so use the preparation commands above for an external-prompt audit.

For `eval`, set `EVAL_TAG` and comma-separated `EVAL_ROWS`. For the historical subset, `official` requires `OFFICIAL_ROW`, `EVAL_TAG` and the provider's `BENCH_SETUP` directory containing `common.env`, benchmark generators, scorer code and model paths. Set `EVAL_PY` and `EVAL_ACCELERATE` for the scoring environment. `OFFICIAL_SUBSET=1` selects fixed strides. `OFFICIAL_SUBSET=0` requests full generation. Use one fresh output directory per row and protocol to avoid cached images from other runs.

By default, RunAI jobs write training outputs to `$RUNS/<job>/run` and place training and evaluation events in `$RUNS/tensorboard/<job>`. The handoff's older location was `$REPO/tensorboard`. The external scoring stack and original cache must be supplied by their owner.
