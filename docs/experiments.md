# Experiment record • 27 November – 6 December 2026

The experiment archive starts at Git commit `4e27511`. This public record summarizes the handoff and chronological job notes. The source handoff SHA-256 is `e82619408aba022eadeeec9f4051e74e62cd86d7e6bc15393dd376ea6e3aacca`. The cut-off for pending work is **6 December 2026, 19:35 UTC**. [Data locations](../data/README.md) · [Results](../result/README.md) · [Interpretation](analysis.md)

## Run map

Resolve each directory under the provider's `$RUNS`. Training checkpoints live in `run/step-XXXXXX.pt` and logs in `run/metrics.jsonl`. A step number identifies an update attempt. The image budgets below use nominal rollout × steps.

| CSV run ID | Relative run directory | GPUs | Steps × batch | Notes |
| --- | --- | --- | --- | --- |
| joint_fixed | `kale_11282258` | 4 H100 | 1,984 × 64 | λ = .00495, 6.86 GPU-h |
| joint_mmd | `kale_mmd_12020829` | 4 A100 | 1,984 × 64 | Closed-form witness, subset only |
| joint_ess30 | `kale_ess30_12020831` | 4 A100 | 1,984 × 64 | 7.48 GPU-h, zero rejected fits |
| joint_irdm | `irdm_11280437` | 4 H100 | 62 → 310 × 2,048 | Historical trainer unavailable, 45.9 GPU-h |
| panel_kale_025 | `irdm_paper_pk3kale30-full_12032133` | 2 H100 | 1,984 × 64 | 9.46 GPU-h |
| panel_kale_1 | `irdm_paper_pk3s1kale30-full_12050246` | 2 H100 | 1,984 × 64 | 10.99 GPU-h |
| panel_kale_2 | `irdm_paper_pk3s2kale30-full_12060047` | 2 H100 | 1,984 × 64 | 13.40 GPU-h, 12 rejected Inception fits |
| panel_irdm_025 | `irdm_paper_pk3irdm-full_12032209` | 2 H100 | 310 × 2,048 | Subset at steps 62 and 310 |
| panel_irdm_1 | `irdm_paper_pk3s1irdm-full_12060045` | 2 H100 | 310 × 2,048 | FD through step 310, subset through 62 |

The `teacher25`, `four_step` and `initial` rows are references. The “full” suffix in provider job names describes production-length runs. The measured panel rows all use LoRA. The 10-encoder full-transformer configuration only completed a smoke test.

## Implementation and diagnostics

- **Shared student.** FLUX.2 klein base 4B, LoRA rank 96 and α 192, time 999, context 512, CFG 1, noise minus velocity, resolution 512². AdamW with learning rate 2.83e−6, betas .9/.95 and zero weight decay. Seed 0. [Student](../src/kale_dv/models/student.py) · [Sampler](../src/kale_dv/models/sampling.py)
- **Joint kernel.** SigLIP2 image, MAE and Inception plus text weight 1, normalized blocks, four RBF scales, 4,096 random landmarks and clip 1. Offline selection found witness correlations .997/.998 with a 1,024 FIFO and fixed λ .00495. The recorded ESS fraction rose from .0045 to .91 at step 250 and .97 at 1,984. Target .30 lowered λ from about .026 to .000035 over training. [Training points](../result/training.csv)
- **Checks.** The reported FP32/BF16 feature cosine was .9996 but LoRA gradient cosine was .887. Joint training used FP32 towers. At weight 1, shuffled captions cleared the training null at 4,096 and 8,192 but failed at 1,024. The 2,500-row dev split cannot support the larger draws without replacement. The launcher's prepare command omitted external prompt lists. Audit actual split metadata before making leakage claims.
- **Per-encoder kernels.** Three separate joint RBFs, 8,192 k-means landmarks per encoder, ridge 1e−6, normalized SigLIP2 text, clip 4. Each KALE critic uses the FIFO and an ESS target of .30 with up to 1,000 L-BFGS iterations. Each student term divides the fresh mean score by the detached absolute critic objective plus 1e−7. Inception λ fell from .019 to .000038 at scale 1. Compare achieved ESS and failed solves per encoder.
- **Precision detail.** The supplied panel encoder calls the battery with default weight storage, whereas the trainer requests BF16 ViT weights. Both use ViT autocast. The handoff describes BF16 weights on both sides. Verify the extraction environment before attributing small differences to precision. [Encoding](../src/kale_dv/data/encode_panel.py) · [Training](../src/kale_dv/train/irdm.py)
- **Fresh iRDM loss.** The normalized sum stays near three for three positive raw losses. Follow `train/raw/<encoder>` and held-out metrics. At scale 1 from steps 248 to 310, raw Inception, MAE and SigLIP2 losses fell by approximately 28%, 21% and 27%. Bandwidth changes the loss scale.

| Image bandwidth multiplier | Inception σ / mean k_rr | MAE σ / mean k_rr | SigLIP2 σ / mean k_rr |
| --- | --- | --- | --- |
| .25 | 4.88 / .0007 | 2.79 / .0113 | 4.10 / .0006 |
| 1 | 19.5 / .331 | 11.2 / .319 | 16.4 / .327 |
| 2 | 39.0 / .481 | 22.3 / .469 | 32.8 / .479 |

## Reading this checkout

This version reorganizes the archive into the four top-level directories. The trainer delegates panel state and solves to [PanelCritic](../src/kale_dv/train/panel_critic.py). The CLI and saved FIFO fields remain compatible with the archive. Data preparation checks manifest identity and missing indices. The panel trainer skips nonfinite updates, records zero GPU time on CPU and logs skips to TensorBoard. Adaptive joint logs distinguish the study null from the current solve. The launchers read paths and site configuration from the environment, and the encoder loader uses normal PyTorch Hub validation.

## Exclusions and unfinished work

- `kale_11280437` stalled during setup and was replaced by `kale_11282258`. The earlier panel merge `merge_11301758` was superseded.
- `kale_ess10_12020832` used an 80-iteration cap, repeatedly rejected solves and reused a stale witness. Exclude this run. The replacement `kale_ess10fix_12030303` used 1,000 iterations with zero reported failures and 13.5 H100-hours. Its scores were unavailable.
- `kale_mmd_12020922` and `kale_ess30_12021324` are unevaluated duplicate submissions. Same-seed repeats can measure execution variability. Independent seeds are needed for training variation.
- The scale-1 iRDM step-310 subset report (`official_pk3s1irdm310_12070225/summary.json`) and continuation to step 930 were in progress at the cut-off. Their subsequent status is unknown. The old joint iRDM branch was absent from the archive. FD-loss training and panel FIFO MMD scores are also absent.
