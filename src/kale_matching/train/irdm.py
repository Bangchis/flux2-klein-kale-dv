"""Train iRDM, KALE-Matching or FIFO MMD with per-encoder image–text kernels.

The reported LoRA runs use three encoders and the base model. Without --lora
this entry point trains the full four-step transformer as a one-step model.
See docs/experiments.md for the rollout settings used in the reported runs.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist

from kale_matching.data.artifacts import read, write
from kale_matching.models.features import irdm_battery
from kale_matching.models.student import BASE, FOUR_STEP, Student

from .checkpoints import trim_metrics
from .loop import setup_device, sync
from .panel_critic import PanelCritic, paper_kernel
from .step import sample_step


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True, help="panel_reference output: bundles + pool.pt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tensorboard", type=Path)
    p.add_argument("--base", help=f"default {FOUR_STEP}; {BASE} with --lora")
    p.add_argument("--lora", action="store_true", help="LoRA r96 student at t=999, context 512 (quick KALE runs)")
    p.add_argument("--encoders", nargs="+", help="battery subset (default: all 10)")
    p.add_argument("--loss", choices=["irdm", "kale", "mmd"], default="irdm")
    p.add_argument("--shards", type=Path, help="kale/mmd: panel shards holding the reference rows")
    p.add_argument("--capacity", type=int, default=1024, help="kale/mmd: FIFO size")
    p.add_argument("--target-ess", type=float, default=0.3, help="kale: target ESS fraction of the previous witness")
    p.add_argument("--max-iter", type=int, default=1000, help="kale: LBFGS iterations per critic solve")
    p.add_argument("--rollout", type=int, default=10240)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--lr", type=float, default=2.83e-6)
    p.add_argument("--clip", type=float, default=4.)
    p.add_argument("--grad-divisor", type=float, default=1280.)
    p.add_argument("--landmarks", type=int, default=8192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def irdm_loss(refs, feats):
    """Official FLUX loss_fn: sum over encoders of self_normalize(biased Nystrom MMD^2 + k_rr), weight 1."""
    from rdm.compare.grad_balance import self_normalize
    from rdm.compare.mmd_nystrom import mmd_nystrom_loss
    raws = {n: mmd_nystrom_loss(feats[n], r.Z, r.Z2, r.alpha, r.sigma, r.k_rr) for n, r in refs.items()}
    return sum(self_normalize(raw) for raw in raws.values()), {n: float(v.detach()) for n, v in raws.items()}


def run(a):
    from rdm.train.grad_caching import gradcache_backward
    from rdm.train.joint_objective import JointObjective
    from rdm.train.references import load_reference_packs
    from torch.distributed.optim import ZeroRedundancyOptimizer
    wall_start = time.monotonic()
    device, rank, world = setup_device(a.device)
    gpu_count = world if device.type == "cuda" else 0
    if min(a.rollout, a.microbatch, a.save_every, a.steps, a.capacity) < 1:
        raise ValueError("Rollout, microbatch, steps, save interval and capacity must be positive")
    if not math.isfinite(a.grad_divisor) or a.grad_divisor <= 0:
        raise ValueError("--grad-divisor must be positive and finite")
    if a.loss == "kale" and not 0 < a.target_ess < 1:
        raise ValueError("--target-ess must be in (0, 1)")
    if a.rollout % (a.microbatch * world):
        raise ValueError("rollout must equal microbatch x world x chunks")
    use_fifo = a.loss != "irdm"
    if use_fifo and (a.shards is None or a.capacity % world):
        raise ValueError("--loss kale/mmd needs --shards and a capacity divisible by the world size")
    battery = irdm_battery(device, bf16=True, names=a.encoders)
    names = battery.names
    refs = load_reference_packs({n: str(a.reference / f"{n}_joint_M{a.landmarks}.pt") for n in names},
                                device=device)
    pool = read(a.reference / "pool.pt")
    captions, tau = pool["captions"], pool["tau"].float()
    joint = JointObjective(tau.to(device), {n: r.beta for n, r in refs.items()})
    base = a.base or (BASE if a.lora else FOUR_STEP)
    timestep, text_len = (999, 512) if a.lora else (1000, 48)
    config = dict(arm="irdm_paper", loss=a.loss, lora=a.lora, base=base, reference=str(a.reference), encoders=names,
                  landmarks=a.landmarks, rollout=a.rollout, microbatch=a.microbatch, world=world, lr=a.lr,
                  clip=a.clip, grad_divisor=a.grad_divisor, steps=a.steps, save_every=a.save_every, seed=a.seed,
                  timestep=timestep, text_len=text_len, battery_bf16=True, prompts=len(captions))
    if use_fifo:
        config.update(shards=str(a.shards), capacity=a.capacity, max_iter=a.max_iter,
                      **({"target_ess": a.target_ess} if a.loss == "kale" else {}))
    student = Student(device, base=base, seed=a.seed, timestep=timestep, sigma=1., full=not a.lora,
                      text_len=text_len)
    params = student.parameters()
    adam = dict(lr=a.lr, betas=(.9, .95), weight_decay=0.)
    optimizer = ZeroRedundancyOptimizer(params, torch.optim.AdamW, **adam) if world > 1 else \
        torch.optim.AdamW(params, **adam)
    local = getattr(optimizer, "optim", optimizer)  # this rank's optimizer shard

    a.out.mkdir(parents=True, exist_ok=True)
    step0, seconds0, last = 0, 0., None
    if a.resume:
        last = read(a.out / "last.pt")
        if {k: v for k, v in last["config"].items() if k != "steps"} != \
                {k: v for k, v in config.items() if k != "steps"}:
            raise ValueError("Resume requires the original run configuration")
        if a.lora:
            student.load_adapter(last["adapter"])
        else:
            student.net.load_state_dict(last["transformer"])
        local.load_state_dict(read(a.out / f"opt-rank{rank}-{last['step']:06d}.pt"))
        step0, seconds0 = last["step"], last["seconds"]
        if rank == 0:
            trim_metrics(a.out / "metrics.jsonl", step0)
    elif any(a.out.iterdir()):
        raise FileExistsError("Choose an empty run directory, or pass --resume")
    if world > 1:
        dist.barrier()  # every rank checks the run directory before rank 0 writes into it
    writer = None
    if rank == 0 and a.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(a.tensorboard, purge_step=step0 + 1)

    def encode(chunk):
        ids, seeds = chunk
        images = student([captions[i] for i in ids.tolist()], seeds)
        return joint.apply(battery(images), ids.to(device))

    if use_fifo:
        critic = PanelCritic(refs, pool, a, rank, world, device)
        if last is not None:
            critic.restore(last["critic"])
        else:
            ids, seeds = sample_step(a.capacity // world, len(captions), a.seed, 0, rank)
            critic.prefill(encode, ids, seeds, a.microbatch)
    del last
    if rank == 0:
        write(a.out / "config.json", config)

    for step in range(step0 + 1, a.steps + 1):
        sync(device)
        begin = time.monotonic()
        ids, seeds = sample_step(a.rollout // world, len(captions), a.seed, step, rank)
        chunks = list(zip(ids.split(a.microbatch), seeds.split(a.microbatch)))
        optimizer.zero_grad(set_to_none=True)
        if use_fifo:
            loss, feats = critic.backward(encode, chunks, a.rollout, a.grad_divisor)
        else:
            loss, raws = gradcache_backward(chunks, encode, lambda f: irdm_loss(refs, f),
                                            scale=1. / a.grad_divisor, gather=world > 1)
            logs = {f"raw/{n}": v if math.isfinite(v) else None for n, v in raws.items()}
        if world > 1:
            for p in params:
                dist.all_reduce(p.grad)
        norm = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
        skipped = not (math.isfinite(loss) and math.isfinite(norm))
        if not skipped:
            optimizer.step()
        sync(device)
        critic_start = time.monotonic()
        if use_fifo:
            logs = {} if skipped else critic.refresh(feats, ids)
            logs["critic_s"] = time.monotonic() - critic_start
        sync(device)
        seconds = seconds0 + time.monotonic() - wall_start
        if rank == 0:
            metrics = dict(step=step, loss=loss if not skipped else None, skipped=skipped,
                           grad_norm=norm if math.isfinite(norm) else None,
                           seconds=time.monotonic() - begin, gpu_hours=seconds * gpu_count / 3600,
                           images_with_grad=step * a.rollout, **logs)
            with (a.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(metrics, allow_nan=False) + "\n")
            if writer is not None:
                for k, v in metrics.items():
                    if isinstance(v, (int, float)) and k != "step" and math.isfinite(v):
                        writer.add_scalar(f"train/{k}", v, step)
                writer.flush()
            print(f"step {step} loss {loss:.4f} grad_norm {norm:.3g} {metrics['seconds']:.0f}s", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            save(a.out, config, student, local, step, seconds, world, rank, gpu_hours=seconds * gpu_count / 3600,
                 critic=critic.state_dict() if use_fifo and rank == 0 else None)
    if writer is not None:
        writer.close()


def save(out, config, student, local, step, seconds, world, rank, gpu_hours, critic=None):
    """step-XXXXXX.pt for eval (bf16 DiT, or the fp32 LoRA adapter); last.pt (fp32 weights, critic state) + per-rank
    optimizer shards for resume."""
    write(out / f"opt-rank{rank}-{step:06d}.pt", local.state_dict())
    if world > 1:
        dist.barrier()
    if rank == 0:
        record = dict(config=config, step=step, gpu_hours=gpu_hours,
                      images_with_grad=step * config["rollout"])
        if config["lora"]:
            milestone = latest = dict(adapter=student.adapter_state())
        else:
            state = {k: v.detach().cpu() for k, v in student.net.state_dict().items()}
            milestone, latest = dict(transformer={k: v.bfloat16() for k, v in state.items()}), dict(transformer=state)
        write(out / f"step-{step:06d}.pt", dict(record, **milestone))
        write(out / "last.pt", dict(record, **latest, seconds=seconds, critic=critic))
        print(f"saved step {step}", flush=True)
    if world > 1:
        dist.barrier()
    for old in out.glob(f"opt-rank{rank}-*.pt"):
        if old.name != f"opt-rank{rank}-{step:06d}.pt":
            old.unlink()


def main():
    try:
        run(parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
