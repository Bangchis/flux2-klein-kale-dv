"""Fit a KALE-Matching or MMD witness and check its stationarity."""
from dataclasses import dataclass
import math
import time

import torch

from .buffer import Buffer  # Also available here for existing callers.
from .losses import critic_objective

objective = critic_objective  # Backward-compatible import path.


@dataclass
class Fit:
    beta: torch.Tensor
    metrics: dict


def solve(kernel, fake_mean, lam, previous=None, ref_indices=None, max_iter=80,
          atol=1e-9, rtol=1e-3):
    """Maximize J, validate the residual in original alpha coordinates, then commit."""
    if math.isnan(lam) or lam <= 0 or max_iter < 1:
        raise ValueError("lambda must be positive; max_iter must be positive")
    ref = kernel.ref if ref_indices is None else kernel.ref[ref_indices]
    q = kernel.mean if ref_indices is None else ref.mean(0)
    m = fake_mean.detach().to(q)
    if not torch.isfinite(m).all():
        raise ValueError("Nonfinite fake feature mean")
    delta = m - q
    scale = (kernel.C @ delta).norm().item()
    seed = torch.zeros_like(m) if previous is None else previous.detach()
    failure = None
    if lam == math.inf:
        beta = delta
    else:
        with torch.enable_grad():
            beta = seed.clone().requires_grad_()
            opt = torch.optim.LBFGS([beta], max_iter=max_iter, history_size=10,
                                    line_search_fn="strong_wolfe", tolerance_grad=1e-12,
                                    tolerance_change=1e-17)

            def closure():
                opt.zero_grad()
                loss = -critic_objective(beta, m, ref, lam)
                loss.backward()
                return loss

            try:
                opt.step(closure)
            except torch.OutOfMemoryError:
                raise
            except (IndexError, RuntimeError) as exc:
                if previous is None:
                    raise ArithmeticError("Initial critic line search failed") from exc
                failure = str(exc)
        beta = beta.detach()

    @torch.no_grad()
    def diagnose(b):
        scores = ref @ b
        if lam == math.inf:
            kl, ess, tilted = 0., 1., q
        else:
            logw = torch.log_softmax(scores / lam, 0)
            w = logw.exp()
            tilted = w @ ref
            ess = (len(w) * w.square().sum()).reciprocal().item()
            kl = (w @ (logw + math.log(len(w)))).item()
        residual = (kernel.C @ (m - tilted - b)).norm().item()
        value = critic_objective(b, m, ref, lam).item()
        return dict(critic_J=value, regularized_DV=None if lam == math.inf else value / lam,
                    ess_frac=ess, kl_ref_tilt=kl, witness_gap=(delta @ b).item(),
                    stationarity=residual, stationarity_threshold=atol + rtol * scale,
                    critic_gap_rel=residual / max(scale, atol))

    stats = diagnose(beta)
    ok = failure is None and all(math.isfinite(v) for v in stats.values() if v is not None)
    ok = ok and stats["stationarity"] <= stats["stationarity_threshold"]
    if not ok:
        if previous is None:
            raise ArithmeticError(f"Initial critic solve failed: {stats}")
        candidate = stats["stationarity"]
        beta = seed.clone()
        stats = diagnose(beta)
        stats["rejected_stationarity"] = candidate if math.isfinite(candidate) else None
        if failure is not None:
            stats["solve_error"] = failure
    stats["critic_solve_failed"] = int(not ok)
    return Fit(beta.detach(), stats)


def ess_lambda(scores, target, iters=60):
    """lambda at which softmax(scores / lambda) has effective sample fraction `target` (ESS rises with lambda)."""
    s = scores - scores.max()
    spread = s.std().item()
    if not math.isfinite(spread) or spread <= 0:
        raise ArithmeticError("Constant witness on the reference; cannot set lambda by ESS")
    lo, hi = math.log(spread * 1e-4), math.log(spread * 1e4)
    for _ in range(iters):
        mid = (lo + hi) / 2
        w = torch.softmax(s / math.exp(mid), 0)
        lo, hi = (mid, hi) if (len(w) * w.square().sum()).reciprocal().item() < target else (lo, mid)
    return math.exp((lo + hi) / 2)


def fit_critic(kernel, buffer, config, previous=None):
    regularization = math.inf if config["lambda"] is None else config["lambda"]
    ref_ids = buffer.ids if config["reference_mode"] == "matched" else None
    fake_mean = buffer.feature_sum / buffer.capacity
    calibration_s = 0.
    if config.get("target_ess") is not None:
        start = time.perf_counter()
        # Calibrate on the previous accepted witness (MMD at step zero).
        # The newly fitted witness can have a different realized ESS.
        ref = kernel.ref if ref_ids is None else kernel.ref[ref_ids]
        witness = fake_mean.to(ref) - ref.mean(0) if previous is None else previous.to(ref)
        regularization = ess_lambda(ref @ witness, config["target_ess"]) * config.get("fixed_factor", 1.)
        calibration_s = time.perf_counter() - start
    fit = solve(kernel, fake_mean, regularization, previous=previous, ref_indices=ref_ids,
                max_iter=config["max_iter"])
    fit.metrics["lambda"] = None if regularization == math.inf else regularization
    fit.metrics["calibration_s"] = calibration_s
    return fit
