"""Train the original fixed-lambda KALE-DV arm or its same-buffer MMD control."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from critic_study import feature_bank
from data import digest, read, write
from kale import Buffer, Kernel, solve
from models import ImageFeatures, Student
from pool import adapter_hash


def sample_step(count, population, seed, step, rank):
    # Separate, reproducible streams; independent of microbatching and checkpoint restarts.
    rng = torch.Generator().manual_seed(seed + rank + 1000003 * step)
    noise = torch.Generator().manual_seed(seed + rank + 1000003 * step + 2**48)
    return torch.randint(population, (count,), generator=rng), torch.randint(2**62, (count,), generator=noise)


def gather(x, world):
    if world == 1:
        return x
    parts = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(parts, x.contiguous())
    return torch.cat(parts)


def choose(study, arm):
    selected = study["selected"]
    if arm == "mmd":
        return next(r for r in study["rows"] if r["capacity"] == selected["capacity"]
                    and r["arm"] == "mmd" and "error" not in r)
    return selected


def run(a):
    wall_start = time.monotonic()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(a.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", device.index or 0)))
        torch.cuda.set_device(device)
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    if a.batch % world or a.batch < world or min(a.microbatch, a.steps, a.batch) < 1:
        raise ValueError("Positive batch must divide evenly across ranks")
    bank, pool = read(a.reference), read(a.pool)
    report = json.loads(a.study.read_text(encoding="utf-8"))
    if bank["artifact_id"] != report["artifact_id"] or bank["artifact_id"] != pool["artifact_id"]:
        raise ValueError("Study or pool belongs to a different reference")
    if report["pool_id"] != pool["pool_id"]:
        raise ValueError("Study belongs to a different step-0 pool")
    selected = choose(report, a.arm)
    lam = math.inf if selected["lambda"] is None else selected["lambda"]
    n = selected["capacity"]
    config = bank["feature_config"]
    opt_config = dict(arm=selected["arm"], batch=a.batch, microbatch=a.microbatch, steps=a.steps,
                      world=world, lr=a.lr, clip=a.clip, max_iter=a.max_iter, seed=a.seed,
                      reference_mode=a.reference_mode, artifact_id=bank["artifact_id"],
                      pool_id=pool["pool_id"], split_hash=bank["split_hash"],
                      study_hash=digest(report), base=pool["base"], sigma=pool["sigma"],
                      capacity=n, **{"lambda": selected["lambda"]})
    if a.reference_mode == "matched" and selected["arm"] != "mmd":
        raise ValueError("Prompt-matched mean is the MMD ablation; DV uses the global log partition")
    a.out.mkdir(parents=True, exist_ok=True)
    checkpoint = a.out / "last.pt"
    if not a.resume and any(a.out.iterdir()):
        raise FileExistsError("Choose an empty run directory, or pass --resume")
    if world > 1:
        dist.barrier()
    kernel = Kernel(bank["kernel"], device, with_reference=rank == 0)
    student = Student(device, base=pool["base"], seed=pool["seed"], sigma=pool["sigma"])
    initial_hash = adapter_hash(student.adapter_state())
    if initial_hash != pool["adapter_hash"]:
        raise ValueError("Step-0 adapter differs from the adapter used to build the pool")
    opt_config["initial_adapter_hash"] = initial_hash
    encoder = ImageFeatures(device, fp32=config["encoder_dtype"] == "fp32")
    params = student.parameters()
    optimizer = torch.optim.AdamW(params, lr=a.lr, betas=(.9, .95), weight_decay=0.)
    local_batch = a.batch // world
    start_step, elapsed, drift_sum = 0, 0., 0.
    beta = torch.zeros(len(kernel.L), dtype=torch.float64, device=device)
    if rank == 0:
        buffer = Buffer(n, pool["z"][:n].to(device), pool["ids"][:n].to(device))
    if a.resume:
        saved = read(checkpoint)
        if saved["config"] != opt_config:
            raise ValueError("Resume requires the original run configuration and artifacts")
        student.load_adapter(saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        start_step, elapsed, drift_sum = saved["step"], saved["seconds"], saved["drift_sum"]
        beta.copy_(saved["beta"])
        if rank == 0:
            buffer = Buffer(n, saved["z"].to(device), saved["ids"].to(device))
            buffer.cursor = saved["cursor"]
            # Discard partial steps logged after the last atomic checkpoint.
            log = a.out / "metrics.jsonl"
            lines = []
            for line in log.read_text(encoding="utf-8").splitlines():
                try:
                    if json.loads(line)["step"] <= start_step:
                        lines.append(line)
                except json.JSONDecodeError:
                    break
            log.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        del saved
    if rank == 0:
        kernel_sum = feature_bank(kernel, buffer.z).sum(0)
        if not a.resume:
            ref_ids = buffer.ids if a.reference_mode == "matched" else None
            beta = solve(kernel, kernel_sum / n, lam, ref_indices=ref_ids, max_iter=a.max_iter).beta
            write(a.out / "config.json", opt_config)
    if world > 1:
        dist.broadcast(beta, src=0)
    cuts = {math.ceil(a.steps * f / 4) for f in (1, 2, 3, 4)}
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    previous_seconds = elapsed
    gpu_count = world if device.type == "cuda" else 0
    for step in range(start_step + 1, a.steps + 1):
        sync()
        begin = time.monotonic()
        ids, seeds = sample_step(local_batch, len(bank["captions"]), a.seed, step, rank)
        optimizer.zero_grad(set_to_none=True)
        local_z = []
        total_loss = torch.zeros((), device=device, dtype=torch.float64)
        for i in range(0, local_batch, a.microbatch):
            idx = ids[i:i + a.microbatch]
            captions = [bank["captions"][j] for j in idx.tolist()]
            pixels = student(captions, seeds[i:i + len(idx)])
            z = encoder(pixels, bank["text"][idx].to(device), config["text_weight"])
            loss = kernel.score(z, beta).sum() / local_batch
            loss.backward()
            total_loss += loss.detach()
            local_z.append(z.detach())
        if world > 1:
            dist.all_reduce(total_loss)
            total_loss /= world
            for p in params:
                if p.grad is None:
                    raise RuntimeError("An adapter parameter is disconnected from the loss")
                dist.all_reduce(p.grad)
                p.grad.div_(world)
        norm = torch.nn.utils.clip_grad_norm_(params, a.clip, error_if_nonfinite=True)
        if rank == 0:
            before = [p.detach().clone() for p in params]
        optimizer.step()
        if rank == 0:
            with torch.no_grad():
                change = sum((p - b).square().sum() for p, b in zip(params, before))
                previous_norm = sum(b.square().sum() for b in before)
                ratio = (change / previous_norm.clamp_min(1e-30)).sqrt().item()
                drift_sum += ratio
                del before
        new_z = gather(torch.cat(local_z), world)
        new_ids = gather(ids.to(device), world)
        sync()
        critic_start = time.monotonic()
        if rank == 0:
            # O(batch) kernel evaluations; the untouched FIFO entries keep their contribution.
            if len(new_z) >= n:
                kernel_sum = feature_bank(kernel, new_z[-n:]).sum(0)
            else:
                positions = (torch.arange(len(new_z), device=device) + buffer.cursor) % n
                kernel_sum += (kernel.features(new_z) - kernel.features(buffer.z[positions])).sum(0)
            buffer.append(new_z, new_ids)
            matched = buffer.ids if a.reference_mode == "matched" else None
            fit = solve(kernel, kernel_sum / n, lam, previous=beta, ref_indices=matched,
                        max_iter=a.max_iter)
            beta = fit.beta
        if world > 1:
            dist.broadcast(beta, src=0)
        sync()
        end = time.monotonic()
        elapsed = previous_seconds + end - wall_start
        if rank == 0:
            gpu_hours = elapsed * gpu_count / 3600
            # For matched MMD, the reference-vs-itself matched null is exactly zero.
            null_j = 0. if matched is not None else selected["null_J"]
            metrics = dict(**fit.metrics, step=step, student_loss=total_loss.item(),
                           arm=selected["arm"], **{"lambda": selected["lambda"]}, buffer_size=n,
                           null_J=null_j, null_ess=selected["null_ess"], true_update_ratio=ratio,
                           drift_bound=n / a.batch * drift_sum / step, grad_norm=float(norm),
                           generated_with_grad=a.batch, generated_no_grad=0,
                           cumulative_grad_images=step * a.batch, generation_update_s=critic_start - begin,
                           critic_s=end - critic_start, replay_s=0., seconds=end - begin,
                           gpu_count=gpu_count, gpu_hours=gpu_hours)
            with (a.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(metrics, allow_nan=False) + "\n")
            if step in cuts:
                adapter = student.adapter_state()
                record = dict(config=opt_config, adapter=adapter, step=step, gpu_hours=gpu_hours,
                              images_with_grad=step * a.batch)
                write(a.out / f"step-{step:06d}.pt", record)
                write(checkpoint, dict(**record, optimizer=optimizer.state_dict(), beta=beta.cpu(),
                                        seconds=elapsed, drift_sum=drift_sum, cursor=buffer.cursor,
                                        z=buffer.z.cpu(), ids=buffer.ids.cpu()))
                print(f"step={step} images={step * a.batch} GPU-h={gpu_hours:.4f}", flush=True)
        if world > 1 and step in cuts:
            dist.barrier()
    if rank == 0 and start_step < a.steps:
        seconds = previous_seconds + time.monotonic() - wall_start
        write(a.out / "compute.json", dict(arm=selected["arm"], steps=a.steps, gpu_count=gpu_count,
              gradient_images=a.steps * a.batch, forward_only_images=0, seconds=seconds,
              gpu_hours=seconds * gpu_count / 3600))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=["kale", "mmd"], default="kale")
    p.add_argument("--reference-mode", choices=["global", "matched"], default="global")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=64, help="Global batch across all GPUs")
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--steps", type=int, default=1984)
    p.add_argument("--max-iter", type=int, default=80)
    p.add_argument("--lr", type=float, default=2.83e-6)
    p.add_argument("--clip", type=float, default=1.)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    try:
        run(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
