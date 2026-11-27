# KALE-DV on FLUX.2 klein

Research code for distilling a 25-step text-to-image teacher into a one-step FLUX.2 klein base 4B student. The training script implements KALE-DV and a same-buffer MMD control. The input is an existing cache of 512 × 512 teacher endpoints and their raw captions.

## Motivation

Can a KL-like critic give a one-step text-to-image student a better training signal than maximum mean discrepancy (MMD)? KALE Flow motivates this question by connecting relaxed KL and MMD. We adapt that idea to distillation with a regularized Donsker–Varadhan critic on joint image–caption features. The pairing matters. A student could swap the images for “a cat” and “a dog” and leave the image distribution unchanged. [KALE Flow](https://arxiv.org/abs/2106.08929)

At finite `lambda`, teacher examples with higher critic scores carry more weight when fitting the critic. At infinite `lambda`, those weights are uniform and we recover the MMD witness. With a small buffer, the extra weighting could amplify sampling noise. Before training, we fit critics on two disjoint buffers and check whether their scores agree on held-out examples.

The experiment compares finite `lambda` with MMD using the same student initialization, features, FIFO capacity and number of generated training images. We ask whether the tilt improves the match to the teacher on held-out prompts (DINOv2 FD/KID) and whether images follow their prompts (GenEval). FD-loss and iRDM are planned comparisons in the broader study.

## Project layout

Start with [the training loop](kale_dv/train/loop.py). Each iteration samples prompts and noise, updates the student, then refits the critic for the next iteration.

| To change | Open |
| --- | --- |
| FLUX model and trainable LoRA weights | [models/student.py](kale_dv/models/student.py) |
| One-step sampler, timestep or VAE decoding | [models/sampling.py](kale_dv/models/sampling.py) |
| Frozen feature encoders and the joint embedding | [models/features.py](kale_dv/models/features.py) |
| Student loss or critic objective | [train/losses.py](kale_dv/train/losses.py) |
| Critic solver, kernel or FIFO history | [train/critic.py](kale_dv/train/critic.py) · [kernel.py](kale_dv/kernel.py) · [train/buffer.py](kale_dv/train/buffer.py) |
| Microbatch backward pass or optimizer update | [train/step.py](kale_dv/train/step.py) |
| CLI defaults or checkpoint/resume | [train/config.py](kale_dv/train/config.py) · [train/checkpoints.py](kale_dv/train/checkpoints.py) |
| Teacher data, checkpoint evaluation or CPU tests | [data/](kale_dv/data/) · [eval/](kale_dv/eval/) · [tests/](tests/) |

From the repository root, run `python -m kale_dv.train --help` for training flags and `python -m kale_dv.eval --help` for evaluation flags.

## Objective

For joint image–text features `z`, the witness is `h(z) = k(z,L) @ alpha`. The critic maximizes

```text
J = mean_fifo h(fake) - lambda * logmeanexp_ref(h(teacher) / lambda)
    - 0.5 * alpha.T @ K_LL @ alpha
```

This is an RKHS-regularized, scaled Donsker–Varadhan objective. The student minimizes the mean witness on fresh samples with the critic detached. Each step updates the global FIFO after backpropagation and solves for the next step. At infinite lambda the solution is available in closed form. The original KALE functional uses a different variational form. [KALE Flow](https://arxiv.org/abs/2106.08929)

## Setup

The CPU tests use PyTorch, NumPy and Pillow. Small deterministic fixtures exercise training and evaluation, including a two-process update. You can run the full suite or just the layer you are debugging.

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s tests/unit -v
python -m unittest discover -s tests/integration -v
```

For a real run, install matching CUDA builds of PyTorch and torchvision, then the model dependencies. The FD-Loss checkout supplies its differentiable pretrained image encoders.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/Jiawei-Yang/FD-Loss.git ../FD-Loss
git -C ../FD-Loss checkout 5c03b8112fec8b9432631e4ce053c0d918cc24bc
export FD_LOSS_ROOT="$(cd ../FD-Loss && pwd)"
```

The model hub downloads the [base student](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), [public four-step model](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) and [SigLIP2 text weights](https://huggingface.co/google/siglip2-so400m-patch16-256). FLUX, its text encoder, VAE and the three feature towers share each training GPU. Rank zero additionally holds the FP64 reference matrix (about 2.82 GiB at 92,500 × 4,096). Lower `--microbatch` to reduce activation memory.

## Prepare and select the critic

1. Index your teacher shards. Replace the field names and layout below with the ones in your cache. `flux_tokens` means normalized raster-order tokens `[H*W,128]`, `flux_grid` means the corresponding `[128,H,W]` grid, and `vae_latent` means unpacked latents `[32,2H,2W]` ready for the VAE decoder. Pixel layouts are RGB CHW `rgb_uint8` and `rgb01`. For image files, supply JSONL directly, one object such as `{"caption":"a green bowl","image":"images/0001.png"}` per row. File paths are relative to the index.

```bash
python -m kale_dv.data.index_cache --shards /path/to/teacher-shards --caption-key captions \
  --image-key endpoints --layout flux_tokens --out artifacts/cache-index.jsonl
```

2. Build the joint reference and check the text weight and encoder precision. Supply the external prompt lists for the leakage check. A 100,000-row cache yields 92,500 train rows and 2,500 each for dev, val and test. All copies of a normalized caption stay together. Only train rows enter the landmarks, bandwidth and training sampler.

```bash
python -m kale_dv.data.prepare --manifest artifacts/cache-index.jsonl --out artifacts \
  --external-prompts /path/to/geneval.jsonl /path/to/hpd.json
REF='artifacts/REPLACE_WITH_HASH/reference.pt'
python -m kale_dv.data.check_features conditioning --reference "$REF" --out artifacts/text-check.json
python -m kale_dv.data.check_features precision --reference "$REF" --out artifacts/precision.json
```

Replace the hash in `REF` with the printed directory name. Preparation defaults to three separately normalized image features plus normalized SigLIP2 text at weight 1. The conditioning check measures shuffled captions and a reference null using the same statistic. Dev checks use the capacities that fit without replacement. If the chosen text weight changes, rebuild with `--text-weight`. Image towers default to FP32. Use `--encoder-dtype bf16` only after the feature and LoRA gradient cosines pass on your batch. If the zero-adapter pixel check fails, inspect the one-step path before creating the pool.

3. Generate the common step-zero pool and fit critics offline.

```bash
python -m kale_dv.data.pool --reference "$REF" --out artifacts/pool.pt
python -m kale_dv.train.study --reference "$REF" --pool artifacts/pool.pt --out artifacts/study
```

The pool contains 24,576 forward-only samples. Each combination of FIFO capacity (1,024 / 4,096 / 8,192) and lambda gets two disjoint fake buffers and five reference null draws. The reference artifact fixes the RBF bandwidth on joint features. The study uses one fixed MMD witness scale for the lambda grid and ranks each witness separately on 5,000 unused fakes and the dev teachers. Among rows with both correlations at least 0.8, it takes the smallest lambda and then the smallest capacity. If none qualify it flags the row maximizing the weaker correlation. An infinite-lambda selection is labeled MMD in every output.

Review `artifacts/study/study.csv`, `study.json` and the three reference rows below before starting training. The code ships without experiment results. The full-size study needs your cache and model weights.

## Train after review

For one device, run `python -m kale_dv.train` with the same arguments shown below. The multi-GPU example uses `torchrun` on Linux with CUDA and NCCL. Existing reference artifacts, studies and checkpoints can be used with these commands.

```bash
torchrun --standalone --nproc-per-node=2 --module kale_dv.train --arm kale --reference "$REF" \
  --pool artifacts/pool.pt --study artifacts/study/study.json --out runs/kale
```

Defaults are seed 0, global batch 64, microbatch 4, 1,984 updates, AdamW at 2.83e-6, LoRA rank 96 and scale alpha 192. Initialization produces a zero adapter contribution. The one-step sampler uses pure noise, nominal time 999, CFG 1 and `x0 = noise - sigma * velocity`. The default endpoint coefficient is 1. Set `--sigma` when building the pool if your original sampler used another coefficient and use that same value for the precision check. This standalone implementation has not been verified against the original run2a checkout or teacher shards.

`--arm mmd` uses the selected capacity and the closed-form MMD witness. Its default reference is global. `--reference-mode matched` restricts its reference to the FIFO prompt rows. Finite-lambda KALE-DV uses the global partition function.

`metrics.jsonl` records critic residuals, fallback, the fixed null, tilt ESS, update size, drift, image counts and cumulative GPU-hours. A rejected critic solve retains the previous witness. Check `drift_bound < 0.05` and `critic_solve_failed` during a real run. Adapter checkpoints are written at 25/50/75/100%. `compute.json` records the completed run's total, including setup and checkpoint writes. The pool and study record their own shared preparation costs. Add `--resume` to the same command to resume from the last complete checkpoint, including the optimizer, FIFO and critic.

## Evaluate

Use the identical seed and split for the teacher, four-step model, initial student and trained checkpoints. The default metrics are FD and unbiased polynomial KID on held-out DINOv2 ViT-B/14 features at 224 px. The teacher row records the noise floor on disjoint halves (1,250 per side for a standard split). The main comparison uses all 2,500 rows per side. The teacher's cached images are the reference distribution.

```bash
for ckpt in teacher25 four-step initial; do
  python -m kale_dv.eval --checkpoint "$ckpt" --split val --reference "$REF" \
    --pool artifacts/pool.pt --manifest artifacts/cache-index.jsonl --out eval
done
# INITIAL is the dinov2.pt next to the initial student's metrics.json.
python -m kale_dv.eval --checkpoint runs/kale/step-000496.pt --split val --reference "$REF" \
  --pool artifacts/pool.pt --manifest artifacts/cache-index.jsonl --out eval \
  --compare "$INITIAL"
python -m kale_dv.eval.collect eval/*/metrics.json --out eval/comparison.csv
```

Each row saves PNGs, features and a metrics JSON. Use `--bootstrap 0` for a quick check. The reporting default is 10,000 paired prompt resamples, recomputing statistics on each draw. For a trained arm, compare against the initial student and pass additional baseline feature paths to the same `--compare` argument. Select a checkpoint on val FD-DINOv2, then score that checkpoint once on test.

Use `tests/` to check the software and `--split test` to score a trained model on held-out prompts. Set `BEST` to the checkpoint selected on validation.

```bash
python -m kale_dv.eval --checkpoint "$BEST" --split test --reference "$REF" \
  --pool artifacts/pool.pt --manifest artifacts/cache-index.jsonl --out eval
```

Optional flags extend the same command. Supply the same flags for rows being paired.

- `--diversity` measures across-seed DINOv2 cosine distance for 50 prompts × 8 seeds. The teacher row generates the 25-step samples for this metric.
- `--geneval prompts.jsonl --geneval-root /path/to/geneval --detector /path/to/weights --detector-python /path/to/python` runs the official detector in its own environment. Supply the official task list for test (four samples per prompt) and a disjoint dev list for val (one sample). [GenEval setup and weights](https://github.com/djghosh13/geneval)
- `--hpd hpd.json --reward-python /path/to/python` uses a JSON object with the four HPDv2 category names as keys and raw prompt lists as values. It draws disjoint sets of 100 per category for val and test. Install HPSv2, ImageReward and Transformers in the scoring environment. All three scorers read the same PNGs. PickScore is reported as its raw image–prompt logit. [HPSv2](https://github.com/tgxs002/HPSv2) · [ImageReward](https://github.com/THUDM/ImageReward) · [PickScore](https://huggingface.co/yuvalkirstain/PickScore_v1)
