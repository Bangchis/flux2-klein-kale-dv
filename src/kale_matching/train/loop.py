"""Alternate a one-step student update with a critic fit on the refreshed FIFO."""
import json
import math
import os
import time

import torch
import torch.distributed as dist

from kale_matching.data.artifacts import adapter_hash, write
from kale_matching.kernel import Kernel
from kale_matching.models.features import ImageFeatures
from kale_matching.models.student import Student

from .checkpoints import initialize_state, save_checkpoint
from .config import load_experiment
from .critic import fit_critic
from .step import sample_step, update_student


def setup_device(requested):
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(requested)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", device.index or 0)))
        torch.cuda.set_device(device)
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return device, rank, world


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run(args):
    wall_start = time.monotonic()
    device, rank, world = setup_device(args.device)
    bank, pool, selected, config = load_experiment(args, world)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(args.out.iterdir()):
        raise FileExistsError("Choose an empty run directory, or pass --resume")
    if world > 1:
        dist.barrier()

    kernel = Kernel(bank["kernel"], device, with_reference=rank == 0)
    student = Student(device, base=pool["base"], seed=pool["seed"], sigma=pool["sigma"])
    if adapter_hash(student.adapter_state()) != config["initial_adapter_hash"]:
        raise ValueError("Step-0 adapter differs from the adapter used to build the pool")
    encoder = ImageFeatures(device, fp32=bank["feature_config"]["encoder_dtype"] == "fp32")
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(.9, .95), weight_decay=0.)
    beta = torch.zeros(len(kernel.L), dtype=torch.float64, device=device)
    progress, buffer = initialize_state(args.out, config, pool, student, optimizer, kernel, beta,
                                        resume=args.resume, rank=rank)
    if rank == 0 and not args.resume:
        beta = fit_critic(kernel, buffer, config).beta
        write(args.out / "config.json", config)
    if world > 1:
        dist.broadcast(beta, src=0)
    writer = None
    if rank == 0 and getattr(args, "tensorboard", None):
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(args.tensorboard, purge_step=progress.step + 1)

    first_step = progress.step + 1
    previous_seconds = progress.seconds
    gpu_count = world if device.type == "cuda" else 0
    save_steps = {math.ceil(args.steps * quarter / 4) for quarter in (1, 2, 3, 4)}
    for step in range(first_step, args.steps + 1):
        sync(device)
        begin = time.monotonic()
        ids, seeds = sample_step(args.batch // world, len(bank["captions"]), args.seed, step, rank)
        update = update_student(student, encoder, optimizer, kernel, beta, bank, ids, seeds,
                                microbatch=args.microbatch, clip=args.clip, rank=rank, world=world)
        sync(device)
        critic_start = time.monotonic()
        if rank == 0:
            buffer.append(update.features, update.ids)
            fit = fit_critic(kernel, buffer, config, previous=beta)
            beta = fit.beta
        if world > 1:
            dist.broadcast(beta, src=0)
        sync(device)
        end = time.monotonic()

        if rank == 0:
            progress.step = step
            progress.seconds = previous_seconds + end - wall_start
            progress.drift_sum += update.update_ratio
            gpu_hours = progress.seconds * gpu_count / 3600
            log_step(args, selected, progress, fit, update, gpu_count, gpu_hours,
                     begin, critic_start, end, writer)
            if step in save_steps:
                save_checkpoint(args.out, config, student, optimizer, beta, buffer, progress, gpu_hours)
        if world > 1 and step in save_steps:
            dist.barrier()

    if writer is not None:
        writer.close()
    if rank == 0 and first_step <= args.steps:
        seconds = previous_seconds + time.monotonic() - wall_start
        write(args.out / "compute.json", dict(arm=selected["arm"], steps=args.steps, gpu_count=gpu_count,
              gradient_images=args.steps * args.batch, forward_only_images=0, seconds=seconds,
              gpu_hours=seconds * gpu_count / 3600))


def log_step(args, selected, progress, fit, update, gpu_count, gpu_hours, begin, critic_start, end, writer=None):
    capacity = selected["capacity"]
    metrics = {
        **fit.metrics, "step": progress.step, "student_loss": update.loss, "arm": selected["arm"],
        "lambda": fit.metrics["lambda"], "buffer_size": capacity, "null_ess": selected["null_ess"],
        "null_J": 0. if args.reference_mode == "matched" else selected["null_J"],
        "true_update_ratio": update.update_ratio, "grad_norm": update.grad_norm,
        "drift_bound": capacity / args.batch * progress.drift_sum / progress.step,
        "generated_with_grad": args.batch, "generated_no_grad": 0,
        "cumulative_grad_images": progress.step * args.batch, "generation_update_s": critic_start - begin,
        "critic_s": end - critic_start, "replay_s": 0., "seconds": end - begin,
        "gpu_count": gpu_count, "gpu_hours": gpu_hours,
    }
    if args.target_ess is not None:
        # These null draws use the offline study lambda, not the current adaptive value.
        metrics["study_null_J"] = metrics.pop("null_J")
        metrics["study_null_ess"] = metrics.pop("null_ess")
    with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(metrics, allow_nan=False) + "\n")
    if writer is not None:
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and key != "step":
                writer.add_scalar(f"train/{key}", value, progress.step)
        writer.flush()
