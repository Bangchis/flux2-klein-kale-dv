"""Nyström features for the four-bandwidth RBF kernel (or the paper's single RBF, `multipliers=(1.,)`)."""
import math

import torch


FOUR = (.25, .5, 1., 2.)


def rbf(x, y, sigma2, multipliers=FOUR):
    """Mean of RBFs exp(-||x-y||^2 / (2 sigma2 m)); multipliers m scale the squared bandwidth."""
    dist2 = (x.square().sum(1)[:, None] + y.square().sum(1) - 2 * x @ y.T).clamp_min(0)
    return sum(torch.exp(dist2 * (-0.5 / (sigma2 * m))) for m in multipliers) / len(multipliers)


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
        self.multipliers = tuple(artifact.get("multipliers", FOUR))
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
        return self.whiten(rbf(z.to(self.L), self.L, self.sigma2, self.multipliers))

    def alpha(self, beta):
        return torch.linalg.solve_triangular(self.C.T, beta[:, None], upper=True).flatten()

    def score(self, z, beta):
        # d(loss)/dz survives; neither the old solve nor reference statistics get a gradient.
        return rbf(z.to(self.L), self.L, self.sigma2, self.multipliers) @ self.alpha(beta.detach())


@torch.no_grad()
def feature_bank(kernel, z, chunk=256):
    return torch.cat([kernel.features(batch) for batch in z.split(chunk)])
