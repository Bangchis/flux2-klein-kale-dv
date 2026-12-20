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

from kale_matching.data.artifacts import read, tensor_hash, write
from kale_matching.models.features import irdm_battery
from kale_matching.models.student import BASE, FOUR_STEP, Student

from .checkpoints import trim_metrics
from .loop import setup_device
from .panel_critic import PanelCritic, paper_kernel
from .step import sample_step, gather
from . import temperature
from .fd import FD
from .profile import Meter


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True, help="panel_reference output: bundles + pool.pt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tensorboard", type=Path)
    p.add_argument("--base", help=f"default {FOUR_STEP}; {BASE} with --lora")
    p.add_argument("--lora", action="store_true", help="LoRA r96 student at t=999, context 512 (quick KALE runs)")
    p.add_argument("--encoders", nargs="+", help="battery subset (default: all 10)")
    p.add_argument("--loss", choices=["irdm", "kale", "mmd", "fd"], default="irdm")
    p.add_argument("--backbone", choices=["flux", "sd35", "imagenet"], default="flux")
    p.add_argument("--balanced-fifo", action="store_true", help="retain the same number of rows per rank for K>C")
    p.add_argument("--fd-stats", type=Path)
    p.add_argument("--fd-decay", type=float, default=.999, help="EMA retention per 8 fresh images")
    p.add_argument("--fd-prefill", type=int, default=10000)
    p.add_argument("--fd-ridge", type=float, default=1e-6)
    strategy = p.add_mutually_exclusive_group()
    strategy.add_argument("--fixed-factor", type=float, help="freeze a multiple of fit-0 calibrated lambda")
    strategy.add_argument("--replay", type=Path, help="adaptive lambda_trace.jsonl, including fit 0")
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
    meter = Meter(device, world)
    gpu_count = world if device.type == "cuda" else 0
    if min(a.rollout, a.microbatch, a.save_every, a.steps, a.capacity) < 1:
        raise ValueError("Rollout, microbatch, steps, save interval and capacity must be positive")
    if not math.isfinite(a.grad_divisor) or a.grad_divisor <= 0:
        raise ValueError("--grad-divisor must be positive and finite")
    if a.loss == "kale" and not 0 < a.target_ess < 1:
        raise ValueError("--target-ess must be in (0, 1)")
    if a.rollout % (a.microbatch * world):
        raise ValueError("rollout must equal microbatch x world x chunks")
    use_fifo = a.loss in ("mmd", "kale")
    if a.backbone == "imagenet" and (a.lora or not a.base):
        raise ValueError("ImageNet requires --base <pMF-H checkpoint> and full updates")
    if a.backbone == "sd35" and (not a.lora or not a.base):
        raise ValueError("SD3.5 requires --base <model> and --lora")
    if a.loss == "fd" and (not a.fd_stats or a.fd_prefill < 0 or a.fd_prefill % world or not 0 <= a.fd_decay < 1):
        raise ValueError("FD requires --fd-stats, decay in [0,1) and nonnegative prefill divisible by world")
    if use_fifo and (a.shards is None or a.capacity % world):
        raise ValueError("--loss kale/mmd needs --shards and a capacity divisible by the world size")
    battery = irdm_battery(device, bf16=True, names=a.encoders)
    names = battery.names
    refs = {} if a.loss == "fd" else load_reference_packs(
        {n: str(a.reference / f"{n}_joint_M{a.landmarks}.pt") for n in names}, device=device)
    pool = read(a.reference / "pool.pt")
    captions, tau = pool["captions"], pool["tau"].float()
    conditional = a.loss != "fd" and a.backbone != "imagenet"
    joint = JointObjective(tau.to(device) if conditional else None, {n: r.beta for n, r in refs.items()},
                           enabled=conditional)
    base = a.base or (BASE if a.lora else FOUR_STEP)
    timestep, text_len = (999, 512) if a.lora else (1000, 48)
    if a.backbone != "flux":
        timestep, text_len = (1000, 256) if a.backbone == "sd35" else (None, None)
    config = dict(arm="irdm_paper", loss=a.loss, lora=a.lora, base=base, reference=str(a.reference), encoders=names,
                  landmarks=a.landmarks, rollout=a.rollout, microbatch=a.microbatch, world=world, lr=a.lr,
                  clip=a.clip, grad_divisor=a.grad_divisor, steps=a.steps, save_every=a.save_every, seed=a.seed,
                  timestep=timestep, text_len=text_len, battery_bf16=True, prompts=len(captions))
    if use_fifo:
        config.update(shards=str(a.shards), capacity=a.capacity, max_iter=a.max_iter,
                      **({"target_ess": a.target_ess} if a.loss == "kale" else {}))
    if a.balanced_fifo and use_fifo:
        config.update(balanced_fifo=True)
    temperature.setup(a, names, config)
    fd = None
    if a.loss == "fd":
        config.update(fd_stats=str(a.fd_stats), fd_decay=a.fd_decay, fd_ridge=a.fd_ridge, fd_prefill=a.fd_prefill)
        fd = FD(a.fd_stats, pool, names, device, a.fd_decay ** (a.rollout / 8), a.fd_ridge)
    if a.backbone == "flux":
        student = Student(device, base=base, seed=a.seed, timestep=timestep, sigma=1., full=not a.lora,
                          text_len=text_len)
    else:
        from kale_matching.models.transfer import SD35Student, ImageNetStudent
        config.update(backbone=a.backbone)
        student = (SD35Student if a.lora else ImageNetStudent)(device, base, a.seed)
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
        saved_cost = a.out / f"cost-{step0:06d}.json"
        if saved_cost.is_file():
            seconds0 = json.loads(saved_cost.read_text())["seconds"]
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
        with meter.phase("generation_s"):
            images = student([captions[i] for i in ids.tolist()], seeds)
        with meter.phase("encoding_s"):
            feats = battery(images)
            return joint.apply({k: v.float() for k, v in feats.items()} if fd else feats, ids.to(device))

    if use_fifo:
        critic = PanelCritic(refs, pool, a, rank, world, device)
        if last is not None:
            critic.restore(last["critic"])
        else:
            ids, seeds = sample_step(a.capacity // world, len(captions), a.seed, 0, rank)
            critic.prefill(encode, ids, seeds, a.microbatch)
        if rank == 0:
            temperature.record(a, critic, step0, resume=a.resume)
    if fd:
        if last is not None:
            fd.state = {n: tuple(x.to(device) for x in pair) for n, pair in last["fd_state"].items()}
        elif a.fd_prefill:
            ids, seeds = sample_step(a.fd_prefill // world, len(captions), a.seed, 0, rank)
            fd.prefill(encode, ids, seeds, a.microbatch, world)
    del last
    if world > 1:
        dist.barrier()
    setup = meter.finish()
    if rank == 0:
        write(a.out / "config.json", config)
        panel_path = a.reference / "panel.json"
        if panel_path.is_file():
            panel = json.loads(panel_path.read_text(encoding="utf-8"))
            setup["panel_manifest_hash"] = panel["config"].get("manifest_hash")
        if use_fifo:
            per_rank = a.rollout // world
            retained = min(a.capacity, a.rollout)
            setup["fresh_rows_kept_by_rank"] = (
                [retained // world] * world if a.balanced_fifo else
                [max(0, min(per_rank, retained - per_rank * (world - i - 1))) for i in range(world)])
        write(a.out / f"setup-{step0:06d}.json", dict(**setup, gpu=torch.cuda.get_device_name(device)
              if gpu_count else "cpu", torch=str(torch.__version__), train_row_hash=tensor_hash(pool["rows"])))

    for step in range(step0 + 1, a.steps + 1):
        meter.reset()
        ids, seeds = sample_step(a.rollout // world, len(captions), a.seed, step, rank)
        chunks = list(zip(ids.split(a.microbatch), seeds.split(a.microbatch)))
        optimizer.zero_grad(set_to_none=True)
        with meter.phase("forward_backward_s"):
            if use_fifo:
                loss, feats = critic.backward(encode, chunks, a.rollout, a.grad_divisor)
            else:
                objective = fd.loss if fd else lambda f: irdm_loss(refs, f)
                loss, raws = gradcache_backward(chunks, encode, objective,
                                                scale=1. / a.grad_divisor, gather=world > 1)
                logs = {f"raw/{n}": v if math.isfinite(v) else None for n, v in raws.items()}
        with meter.phase("communication_s"):
            if world > 1:
                for p in params:
                    if p.grad is not None:
                        dist.all_reduce(p.grad)
        with meter.phase("optimizer_s"):
            norm = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
            skipped = not (math.isfinite(loss) and math.isfinite(norm))
            if not skipped:
                optimizer.step()
            if fd:
                fd.commit(skipped)
        calibration_s = 0.
        if use_fifo:
            with meter.phase("critic_s"):
                logs = {} if skipped else critic.refresh(feats, ids, step=step)
                calibration_s = 0. if skipped else critic.calibration_s
        profile = meter.finish(calibration_s=calibration_s)
        step_time = profile.pop("seconds")
        hash_part = gather(torch.cat([ids, seeds]).to(device), world)
        seconds = seconds0 + time.monotonic() - wall_start
        if rank == 0:
            if use_fifo:
                temperature.record(a, critic, step, skipped)
            metrics = dict(step=step, loss=loss if not skipped else None, skipped=skipped,
                           grad_norm=norm if math.isfinite(norm) else None,
                           seconds=step_time, images_s=a.rollout / step_time, gpu_hours=seconds * gpu_count / 3600,
                           sample_hash=tensor_hash(hash_part), **profile,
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
            save_start = time.monotonic()
            save(a.out, config, student, local, step, seconds, world, rank, gpu_hours=seconds * gpu_count / 3600,
                 critic=critic.state_dict() if use_fifo and rank == 0 else None,
                 fd_state=fd.state if fd and rank == 0 else None)
            if rank == 0:
                elapsed = time.monotonic() - save_start
                write(a.out / f"cost-{step:06d}.json", dict(step=step, save_s=elapsed,
                      gpu_hours=(seconds + elapsed) * gpu_count / 3600, seconds=seconds + elapsed))
    if writer is not None:
        writer.close()


def save(out, config, student, local, step, seconds, world, rank, gpu_hours, critic=None, fd_state=None):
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
            if config.get("backbone") == "imagenet":
                milestone, latest = dict(model=state), dict(transformer=state)
            else:
                milestone, latest = dict(transformer={k: v.bfloat16() for k, v in state.items()}), dict(transformer=state)
        write(out / f"step-{step:06d}.pt", dict(record, **milestone))
        write(out / "last.pt", dict(record, **latest, seconds=seconds, critic=critic, fd_state=fd_state))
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
