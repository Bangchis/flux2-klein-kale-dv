"""Joint features, Nyström kernel and the regularized DV witness. Torch only."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


def joint_features(image_blocks, text, text_weight=1.0):
    if not image_blocks or text_weight < 0 or not math.isfinite(text_weight):
        raise ValueError("Expected image features and a finite nonnegative text weight")
    blocks = [F.normalize(x.float(), dim=1) for x in image_blocks]
    blocks.append(text_weight * F.normalize(text.detach().float(), dim=1))
    return F.normalize(torch.cat(blocks, dim=1), dim=1)


def rbf(x, y, sigma2):
    """Mean of four RBFs. Multipliers scale the squared bandwidth."""
    dist2 = (x.square().sum(1)[:, None] + y.square().sum(1) - 2 * x @ y.T).clamp_min(0)
    return sum(torch.exp(dist2 * (-0.5 / (sigma2 * m))) for m in (.25, .5, 1., 2.)) / 4


@torch.no_grad()
def build_kernel(reference, landmarks=4096, seed=0, chunk=512):
    if not 1 <= landmarks <= len(reference) or len(reference) < 2:
        raise ValueError("Too few training rows for the requested landmark count")
    rng = torch.Generator().manual_seed(seed)
    n = len(reference)
    idx = torch.randperm(n, generator=rng)[:landmarks]
    left = torch.randint(n, (min(65536, 8 * n),), generator=rng)
    right = (left + torch.randint(1, n, left.shape, generator=rng)) % n
    distances = []
    for a, b in zip(left.split(chunk), right.split(chunk)):
        distances.append((reference[a].float() - reference[b].float()).square().sum(1))
    sigma2 = torch.cat(distances).median().item()
    if not math.isfinite(sigma2) or sigma2 <= 0:
        raise ValueError("Degenerate training bandwidth; inspect the feature bank")
    L = reference[idx].double()
    gram = rbf(L, L, sigma2)
    # Record any numerical ridge explicitly. Both objectives use this same matrix.
    ridge = 0.
    for jitter in (0., 1e-10, 1e-8, 1e-6):
        regularized = gram + jitter * torch.eye(landmarks, device=L.device, dtype=L.dtype)
        chol, info = torch.linalg.cholesky_ex(regularized)
        if info.item() == 0:
            ridge = jitter
            break
    else:
        raise ValueError("Landmark Gram matrix is not positive definite")
    krl = torch.empty((n, landmarks), dtype=L.dtype, device="cpu")
    for start in range(0, n, chunk):
        batch = reference[start:start + chunk].double()
        krl[start:start + len(batch)] = rbf(batch, L, sigma2).cpu()
    return dict(landmarks=L.cpu(), landmark_indices=idx, sigma2=sigma2,
                K_LL=regularized.cpu(), K_RL=krl, chol=chol.cpu(), ridge=ridge)


class Kernel:
    def __init__(self, artifact, device="cpu", chunk=1024, with_reference=True):
        self.L = artifact["landmarks"].to(device)
        self.sigma2 = artifact["sigma2"]
        self.C = artifact["chol"].to(device)
        if not with_reference:
            return
        rows = artifact["K_RL"]
        self.ref = torch.empty(rows.shape, dtype=self.C.dtype, device=device)
        for start in range(0, len(rows), chunk):
            k = rows[start:start + chunk].to(device)
            self.ref[start:start + len(k)] = self.whiten(k)
        self.mean = self.ref.mean(0)

    def whiten(self, k):
        return torch.linalg.solve_triangular(self.C, k.T, upper=False).T

    def features(self, z):
        return self.whiten(rbf(z.to(self.L), self.L, self.sigma2))

    def alpha(self, beta):
        return torch.linalg.solve_triangular(self.C.T, beta[:, None], upper=True).flatten()

    def score(self, z, beta):
        # d(loss)/dz survives; neither the old solve nor reference statistics get a gradient.
        return rbf(z.to(self.L), self.L, self.sigma2) @ self.alpha(beta.detach())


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
