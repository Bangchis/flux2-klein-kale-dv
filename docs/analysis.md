# What the December experiments establish

**Working hypothesis.** A rolling kernel critic can give a one-step LoRA student frequent updates from small fresh batches. Controlling the concentration of teacher weights may improve the signal when the critic shrinks. The strongest evidence for the second claim comes from the joint-kernel ablation. The per-encoder results establish the performance of the whole recipe. [Scores and protocols](../result/README.md) · [Run record](experiments.md)

## Evidence for the tilt

All three joint runs used a 1,024-row FIFO, the same 4,096 landmarks, batch 64, 1,984 updates and seed 0. MMD and ESS .30 ran on four A100s. Fixed λ ran on four H100s. Differences below are absolute, computed from the rounded reports.

| ESS .30 minus control | HPSv2.1 | HPSv3 | ImageReward | GenEval | DPG | PickScore | Val FD ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIFO MMD | +.0103 | +.66 | +.151 | +.049 | +.2 | +.30 | unavailable |
| Fixed λ | +.0092 | +.74 | +.083 | +.005 | +.7 | +.27 | −11 |

The source table gives DPG 84.1 and 83.9, a small positive difference. The source summary described DPG as an exception. The table takes precedence here. **196 versus 207 compares adaptive and fixed λ.** The joint MMD run has no reported FD. GenEval also differs between fixed λ and MMD (.769 versus .725). ImageReward uses 100 prompts, and repeated-seed variation is unknown.

## What the controller measures

For each joint representation, let $u$ be the whitened Nyström feature, $m$ the FIFO mean, and $u_i$ the features of $N$ training references. With $h(z)=u(z)^T b$, the critic maximizes

$$
J_\lambda(b)=m^T b - \lambda \log\left(\frac{1}{N}\sum_i e^{u_i^T b/\lambda}\right)-\tfrac12\|b\|^2.
$$

For a fixed positive λ, $J_\lambda/\lambda$ is an RKHS-penalized Donsker–Varadhan objective in the student-to-teacher direction. The implementation solves a finite-dimensional problem. KALE Flow motivates the relaxation and has its own variational form. Adaptive λ changes the objective over training. [KALE Flow](https://arxiv.org/abs/2106.08929) · [Solver](../src/kale_dv/train/critic.py)

The teacher weights are $w_i=\mathrm{softmax}(u_i^T b/\lambda)$. The ESS fraction $r$ fixes their concentration through an exact identity

$$
r=\frac{1}{N\sum_i w_i^2}=\frac{1}{1+\chi^2(w\Vert\mathrm{Uniform})}.
$$

A target of .30 corresponds to a chi-squared divergence of 2.33 and an effective count of 27,750 for 92,500 references. Bisection uses the **previous** accepted witness, initialized from MMD. The next fitted witness can attain a different ESS. Report the achieved distribution and rejection rate per encoder. A scalar rescaling of the old scores rescales the chosen λ by the same positive factor and preserves those weights. This is a reason to test the controller against a precomputed annealing schedule.

**Near-uniform weights alone cannot establish that training has reduced to MMD.** As λ tends to infinity the optimum is the MMD witness $b=m-\bar u$. At fixed λ and small centered logits, expansion of the stationarity equation instead gives

$$
b \simeq (I+\mathrm{Cov}_{\rm ref}(u)/\lambda)^{-1}(m-\bar u).
$$

Anisotropic reference covariance can rotate the gradient even when ESS is almost one. In a separate four-point CPU example using this repository's RBF kernel and λ = .00495, ESS is .999939, the cosine between whitened witnesses is .492 and the cosine between feature gradients on separate probes is .580. The gradient norm ratio is .172. This counterexample tests the inference from ESS. The FLUX gradient alignment remains unmeasured. Reproduce it with `python src/scripts/check_ess.py`. [Example](../src/scripts/check_ess.py)

## Which kernel to report

Holding the ESS target, three encoders and rollout fixed, changing the image bandwidth scale from .25 to 1 improved validation FD from 197 to 187, HPSv2.1 from .2781 to .2937 and ImageReward from .603 to .717. The gap was largest early in training (FD 419 versus 270 at step 496). At scale 2, FD reached 190, ImageReward .750 and GenEval .753. Scale 1 is a reasonable primary configuration by validation FD. Scale 2 used 13.40 versus 10.99 H100-hours and had 12 rejected Inception fits.

The kernel effectively multiplies an image RBF by a text RBF because the text block is scaled by $\sigma/s_{txt}$. Thus the explicit text bandwidth stays fixed. The landmarks and normalization can still change. Small mean teacher similarity at .25 is consistent with a local kernel. Measure gradient variance, near-neighbor counts and solve failures across scales to test that explanation.

Cross-family rankings depend on the metric. Joint ESS .30 has higher ImageReward (.758 versus .717), GenEval (.774 versus .753) and PickScore (21.99 versus 21.89) than panel scale 1. The panel also changes image towers' numerical precision, feature scaling, landmarks, per-encoder normalization and clipping. The public four-step model has FD 205.6 and leads all six subset scores. FD measures closeness to the cached teacher in one representation, so both observations can hold together.

## What the iRDM comparison costs

| Panel σ ×1, same base LoRA | Updates | Images/update | Gradient images | H100-hours | Val FD ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| KALE-DV | 496 | 64 | 31,744 | ≈1.9 | 270 |
| iRDM loss | 248 | 2,048 | 507,904 | 31.3 | 272 |
| KALE-DV | 1,984 | 64 | 126,976 | 10.99 | 187 |
| iRDM loss | 62 | 2,048 | 126,976 | 7.9 | 1,860 |
| iRDM loss | 310 | 2,048 | 634,880 | 39.1 | 243.5 |

The first two measured checkpoints are near FD 270 and differ by **16× in gradient images**. One is just above 270. The crossing times between measurements are unknown. The 1.9-hour value comes from summary prose and needs a timestamp check. At equal image count KALE takes 32× as many optimizer steps and about 39% more H100 time. The last observed iRDM interval still improved FD from 272 to 243.5. These data support a budget-specific comparison of recipes. They leave the gain attributable to the loss unresolved.

- The FIFO witness uses projected, historical student features. iRDM evaluates exact repulsion within the fresh rollout and Nyström attraction to the teacher. At λ = ∞ the FIFO objective is half the squared distance between the **projected** feature means. Applying its frozen witness to fresh samples differs from backpropagating the full fresh iRDM estimator. [iRDM §3.2](https://arxiv.org/html/2607.02375v1) · [Reference loss](https://github.com/vita-epfl/RDM/blob/391e2749d8fa078ce3644be2ff9e5afe83ce7a61/rdm/compare/mmd_nystrom.py)
- The published FLUX recipe starts from the four-step model, uses a full transformer, ten encoders, a different reference and rollout 10,240. These experiments use three encoders, base LoRA and the 25-step cache. Name the baseline **iRDM loss on base LoRA**. [FLUX config](https://github.com/vita-epfl/RDM/blob/391e2749d8fa078ce3644be2ff9e5afe83ce7a61/configs/flux.yaml) · [Reference mix](https://github.com/vita-epfl/RDM/blob/391e2749d8fa078ce3644be2ff9e5afe83ce7a61/configs/flux_geall.yaml)
- The reference trainer scales gradients by the inverse of accumulation steps and averages over ranks. The local trainer sums across ranks and divides by 1,280 for all runs. At rollout 2,048 a microbatch of 8 implies a corresponding divisor of 256, or 512 for microbatch 4. Check the saved microbatch, Adam epsilon sensitivity and clipping before attribution. Also count both GradCache forwards, FIFO prefill, preparation and scoring separately. [Reference trainer](https://github.com/vita-epfl/RDM/blob/391e2749d8fa078ce3644be2ff9e5afe83ce7a61/rdm/train/trainer.py) · [Local trainer](../src/kale_dv/train/irdm.py)

## Smallest decisive study

1. **Separate the tilt from the FIFO.** Run panel FIFO MMD at scale 1 with the identical LoRA initialization, three encoders, 1,024 buffer, 64 fresh images, 1,984 steps, normalization and paired seeds. Score the existing joint MMD and repaired ESS .10 checkpoints. Compare a fixed temperature and a frozen replay of the seed-0 λ curve to test whether feedback matters.
2. **Measure the mechanism.** At early, middle and late snapshots fit MMD and DV on the same history. Compare their gradient cosines and norm ratios on identical fresh examples. Repeat with a freshly rebuilt buffer and two independent teacher nulls at each active λ. A 1,024-row FIFO turns over in 16 steps. Test whether stale history or noise explains the gain. Check shuffled captions at the actual capacity.
3. **Stress the baseline.** Try fresh iRDM at rollout 64 and an intermediate rollout with a small LR/divisor check, then compare by updates, gradient images and measured H100-hours. Include the extended large-rollout trace when available. A large-rollout comparison answers a different question from the rollout-64 control.
4. **Confirm generalization.** Use at least three paired training seeds for the winning contrast, choose checkpoints on validation, and score test once. Audit overlap with external prompts, run full benchmarks, report seed dispersion and paired prompt intervals separately, and show same-prompt multi-seed grids and diversity. Preserve paired observations for uncertainty estimates.

A defensible contribution would be a measured trade-off between critic concentration, history bias and small-batch efficiency. Prior work already connects KL with MMD, estimates moments across batches, and studies feature-space distribution matching on FLUX. [KALE Flow](https://arxiv.org/abs/2106.08929) · [FD-loss](https://arxiv.org/abs/2604.28190) · [iRDM](https://arxiv.org/abs/2607.02375) · [MGFlow](https://arxiv.org/abs/2609.35763)
