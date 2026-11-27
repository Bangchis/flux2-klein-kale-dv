"""One student update, including gradient accumulation across microbatches and ranks."""
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .losses import student_loss


def sample_step(count, population, seed, step, rank):
    # Separate, reproducible streams; independent of microbatching and checkpoint restarts.
    rng = torch.Generator().manual_seed(seed + rank + 1000003 * step)
    noise = torch.Generator().manual_seed(seed + rank + 1000003 * step + 2**48)
    ids = torch.randint(population, (count,), generator=rng)
    seeds = torch.randint(2**62, (count,), generator=noise)
    return ids, seeds


def gather(x, world):
    if world == 1:
        return x
    parts = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(parts, x.contiguous())
    return torch.cat(parts)


@dataclass
class StudentUpdate:
    features: torch.Tensor
    ids: torch.Tensor
    loss: float
    grad_norm: float
    update_ratio: float


def update_student(student, encoder, optimizer, kernel, beta, bank, ids, seeds, *,
                   microbatch, clip, rank, world):
    device = beta.device
    optimizer.zero_grad(set_to_none=True)
    features = []
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    for indices, noise_seeds in zip(ids.split(microbatch), seeds.split(microbatch)):
        captions = [bank["captions"][index] for index in indices.tolist()]
        pixels = student(captions, noise_seeds)
        text = bank["text"][indices].to(device)
        embedding = encoder(pixels, text, bank["feature_config"]["text_weight"])
        loss = student_loss(kernel, embedding, beta, local_batch_size=len(ids))
        loss.backward()
        total_loss += loss.detach()
        features.append(embedding.detach())

    params = [param for group in optimizer.param_groups for param in group["params"]]
    if world > 1:
        dist.all_reduce(total_loss)
        total_loss /= world
        for param in params:
            if param.grad is None:
                raise RuntimeError("An adapter parameter is disconnected from the loss")
            dist.all_reduce(param.grad)
            param.grad.div_(world)
    norm = torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True)
    before = [param.detach().clone() for param in params] if rank == 0 else []
    optimizer.step()
    ratio = relative_update(params, before) if rank == 0 else 0.
    del before
    return StudentUpdate(gather(torch.cat(features), world), gather(ids.to(device), world),
                         total_loss.item(), float(norm), ratio)


@torch.no_grad()
def relative_update(params, before):
    change = sum((param - old).square().sum() for param, old in zip(params, before))
    previous_norm = sum(old.square().sum() for old in before)
    return (change / previous_norm.clamp_min(1e-30)).sqrt().item()
