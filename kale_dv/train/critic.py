"""Regularized DV objective, critic solver and its FIFO of paired embeddings."""
from dataclasses import dataclass
import math

import torch


def objective(beta, fake_mean, ref, lam):
    """In whitened coordinates, beta=C.T@alpha and ||h||^2=beta.T@beta."""
    scores = ref @ beta
    if lam == math.inf:
        normalizer = scores.mean()
    else:
        normalizer = lam * (torch.logsumexp(scores / lam, dim=0) - math.log(len(ref)))
    return fake_mean @ beta - normalizer - 0.5 * beta.square().sum()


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
                loss = -objective(beta, m, ref, lam)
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
        value = objective(b, m, ref, lam).item()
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


class Buffer:
    """FIFO of joint embeddings and corresponding train-reference row indices."""
    def __init__(self, capacity, z, ids):
        if capacity < 1 or len(z) < capacity or len(z) != len(ids):
            raise ValueError("Prefill requires at least capacity paired rows")
        self.capacity = capacity
        self.z = z[-capacity:].detach().clone()
        self.ids = ids[-capacity:].detach().clone()
        self.cursor = 0

    @torch.no_grad()
    def append(self, z, ids):
        if len(z) != len(ids):
            raise ValueError("Feature and reference-index counts differ")
        n = self.capacity
        if len(z) >= n:
            self.z.copy_(z[-n:])
            self.ids.copy_(ids[-n:])
            self.cursor = 0
            return
        pos = (torch.arange(len(z), device=self.z.device) + self.cursor) % n
        self.z[pos] = z.detach().to(self.z)
        self.ids[pos] = ids.to(self.ids)
        self.cursor = (self.cursor + len(z)) % n
