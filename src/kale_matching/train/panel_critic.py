"""Per-encoder FIFO witnesses for the panel trainer."""
import math

import torch
import torch.distributed as dist

from kale_matching.data.panel_reference import image_rows, load_shards, shard_positions
from kale_matching.kernel import Kernel, rbf

from .buffer import Buffer
from .critic import fit_critic
from .step import gather

PAPER_JITTER = 1e-6  # build_nystrom_reference jitter of every panel bundle
CRITIC_KEYS = ("critic_J", "lambda", "ess_frac", "kl_ref_tilt", "witness_gap", "stationarity", "critic_solve_failed")


@torch.no_grad()
def paper_kernel(pack, rows=None, chunk=4096):
    """Kernel of one paper bundle: its landmarks Z, k(u, v) = exp(-||u - v||^2 / (2 sigma^2)), K_ZZ + 1e-6 I.
    `rows`, the bundle's [phi | beta * tau] train rows, add the whitened reference a critic is fit on; then
    C^T alpha_bundle must equal its mean, which checks the rows against the bundle."""
    Z = pack.Z.double()
    s2, one = pack.sigma ** 2, (1.,)
    chol = torch.linalg.cholesky(rbf(Z, Z, s2, one) + PAPER_JITTER * torch.eye(len(Z), dtype=Z.dtype, device=Z.device))
    artifact = dict(landmarks=Z, sigma2=s2, multipliers=one, chol=chol)
    if rows is None:
        return Kernel(artifact, Z.device, with_reference=False)
    artifact["K_RL"] = torch.cat([rbf(r.to(Z), Z, s2, one).cpu() for r in rows.split(chunk)])
    kernel = Kernel(artifact, Z.device)
    gap = ((kernel.C.T @ pack.alpha.double() - kernel.mean).norm() / kernel.mean.norm()).item()
    print(f"{pack.name}: {len(rows)} reference rows, bundle alpha gap {gap:.2e}", flush=True)
    if not math.isfinite(gap) or gap > 1e-4:  # aligned rows give ~3e-9 (mae), tau rows shuffled ~0.1
        raise ValueError(f"{pack.name}: reference rows do not reproduce the bundle (alpha gap {gap:.3g})")
    return kernel


class PanelCritic:
    """Each rank holds every FIFO. One rank per encoder fits and broadcasts its witness."""

    def __init__(self, refs, pool, args, rank, world, device):
        self.rank, self.world, self.device = rank, world, device
        self.capacity = args.capacity
        self.schedule = getattr(args, "schedule", None)
        self.factor = getattr(args, "fixed_factor", None)
        self.fit_step = 0
        self.balanced = getattr(args, "balanced_fifo", False)
        self.config = {"lambda": None, "reference_mode": "global", "max_iter": args.max_iter,
                       "target_ess": args.target_ess if args.loss == "kale" else None}
        self.owners = {name: i % world for i, name in enumerate(refs)}
        rows = {}
        if rank in self.owners.values():
            shards = load_shards(args.shards)
            positions = shard_positions(shards, pool["rows"])
            for name, ref in refs.items():
                if self.owners[name] == rank:
                    image = image_rows(shards, positions, name)
                    rows[name] = torch.cat([image, ref.beta * pool["tau"].float()], 1)
            del shards
        self.kernels = {name: paper_kernel(ref, rows.pop(name, None)) for name, ref in refs.items()}
        self.betas = {name: torch.zeros(len(k.L), dtype=torch.float64, device=device)
                      for name, k in self.kernels.items()}
        self.stats = {name: torch.zeros(len(CRITIC_KEYS), dtype=torch.float64, device=device)
                      for name in refs}

    def _load_buffers(self, features, ids, cursor):
        self.buffers = {}
        for name, kernel in self.kernels.items():
            owned = self.owners[name] == self.rank
            self.buffers[name] = Buffer(self.capacity, features[name].to(self.device), ids,
                                        kernel=kernel if owned else None, cursor=cursor)

    def prefill(self, encode, ids, seeds, microbatch):
        with torch.no_grad():
            parts = [encode(chunk) for chunk in zip(ids.split(microbatch), seeds.split(microbatch))]
        features = {name: gather(torch.cat([part[name] for part in parts]).float(), self.world)
                    for name in self.kernels}
        self._load_buffers(features, gather(ids.to(self.device), self.world), cursor=0)
        self._fit(first=True)

    def _fit(self, first=False):
        self.calibration_s = 0.
        for name, owner in self.owners.items():
            if owner == self.rank:
                previous = None if first else self.betas[name]
                config = self.config.copy()
                if self.schedule is not None:
                    config.update(target_ess=None)
                    config["lambda"] = self.schedule[self.fit_step][name]
                elif self.factor is not None:
                    if first:
                        config["fixed_factor"] = self.factor
                    else:
                        config.update(target_ess=None)
                        config["lambda"] = self.stats[name][CRITIC_KEYS.index("lambda")].item()
                fit = fit_critic(self.kernels[name], self.buffers[name], config, previous=previous)
                self.calibration_s += fit.metrics["calibration_s"]
                self.betas[name].copy_(fit.beta)
                values = [math.nan if fit.metrics[k] is None else fit.metrics[k] for k in CRITIC_KEYS]
                self.stats[name].copy_(torch.tensor(values, dtype=torch.float64))
        if self.world > 1:
            for name, owner in self.owners.items():
                dist.broadcast(self.betas[name], src=owner)
                dist.broadcast(self.stats[name], src=owner)

    def backward(self, encode, chunks, rollout, grad_divisor):
        """Score fresh samples with the previous FIFO witness, normalized by its |J|."""
        norms = {name: stats[0].abs().item() + 1e-7 for name, stats in self.stats.items()}
        total = torch.zeros((), dtype=torch.float64, device=self.device)
        parts = []
        for chunk in chunks:
            features = encode(chunk)
            loss = sum(kernel.score(features[n], self.betas[n]).sum() / norms[n]
                       for n, kernel in self.kernels.items()) / rollout
            (loss / grad_divisor).backward()
            total += loss.detach()
            parts.append({name: value.detach().float() for name, value in features.items()})
        if self.world > 1:
            dist.all_reduce(total)
        return total.item(), {n: torch.cat([p[n] for p in parts]) for n in self.kernels}

    def refresh(self, features, ids, step=None):
        self.fit_step = self.fit_step + 1 if step is None else step
        if self.balanced and len(ids) * self.world > self.capacity:
            keep = self.capacity // self.world
            ids = ids[-keep:]
            features = {n: z[-keep:] for n, z in features.items()}
        ids = gather(ids.to(self.device), self.world)
        for name, buffer in self.buffers.items():
            buffer.append(gather(features[name], self.world), ids)
        self._fit()
        return self.logs()

    def logs(self):
        return {f"{key}/{name}": value if math.isfinite(value) else None
                for name, stats in self.stats.items() for key, value in zip(CRITIC_KEYS, stats.tolist())}

    def state_dict(self):
        first = next(iter(self.buffers.values()))
        return dict(beta={n: b.cpu() for n, b in self.betas.items()},
                    stats={n: s.cpu() for n, s in self.stats.items()},
                    z={n: b.z.cpu() for n, b in self.buffers.items()},
                    ids=first.ids.cpu(), cursor=first.cursor)

    def restore(self, saved):
        for name in self.kernels:
            self.betas[name].copy_(saved["beta"][name])
            self.stats[name].copy_(saved["stats"][name])
        self._load_buffers(saved["z"], saved["ids"].to(self.device), saved["cursor"])
