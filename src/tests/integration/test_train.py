from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn import functional as F

from kale_matching.data.artifacts import adapter_hash, read, write
from kale_matching.data.cache import split_rows
from kale_matching.data.prepare import make_bank
from kale_matching.models.features import joint_features
from kale_matching.train import loop
from kale_matching.train.study import study

torch.set_num_threads(1)


class TinyStudent(nn.Module):
    def __init__(self, device, base, seed, sigma):
        super().__init__()
        torch.manual_seed(seed)
        self.a = nn.Parameter(torch.randn(2, 4) * .1)
        self.b = nn.Parameter(torch.zeros(4, 2))

    def forward(self, captions, seeds):
        x = torch.stack([torch.randn(4, generator=torch.Generator().manual_seed(int(s))) for s in seeds])
        return x + F.linear(F.linear(x, self.a), self.b)

    def parameters(self):
        return [self.a, self.b]

    def adapter_state(self):
        return {n: p.detach().clone() for n, p in self.named_parameters()}

    def load_adapter(self, state):
        self.load_state_dict(state)


class TinyEncoder:
    def __init__(self, device, fp32):
        pass

    def __call__(self, x, text, w):
        return joint_features([x], text, w)


def toy_run(root):
    torch.manual_seed(125)
    rows = [dict(caption=f"caption {i}") for i in range(80)]
    splits = split_rows([r["caption"] for r in rows], holdout=8)
    text = torch.randn(80, 3)
    z = joint_features([torch.randn(80, 4) + .8], text)
    bank = make_bank(rows, splits, z, text, dict(text_weight=1., encoder_dtype="fp32"), 8, 0, "cpu")
    ids = torch.arange(56) % len(bank["train_z"])
    pool = dict(ids=ids, z=joint_features([torch.randn(56, 4)], bank["text"][ids]),
                artifact_id=bank["artifact_id"], pool_id="tiny", seed=0, sigma=1.,
                base="fixture", adapter_hash=adapter_hash(TinyStudent("cpu", "", 0, 1.).adapter_state()))
    report = study(bank, pool, "cpu", sizes=(8, 16), factors=(1., 3.), holdout=12, null_draws=3)
    # Exercise finite-lambda training even if the small study selects MMD.
    report["selected"] = next(r for r in report["rows"] if r["arm"] == "kale" and "error" not in r)
    write(root / "bank.pt", bank)
    write(root / "pool.pt", pool)
    write(root / "study.json", report)
    args = SimpleNamespace(reference=root / "bank.pt", pool=root / "pool.pt",
            study=root / "study.json", out=root / "run", arm="kale", seed=0,
            device="cpu", steps=4, batch=4, microbatch=2, max_iter=80, lr=.003,
            clip=1., reference_mode="global", resume=False, target_ess=None)
    return args, report


def train_worker(rank, args, port):
    store = dist.TCPStore("127.0.0.1", port, is_master=False, timeout=timedelta(seconds=30),
                          use_libuv=False)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        with patch.dict(os.environ, RANK=str(rank), WORLD_SIZE="2"), \
                patch.object(loop, "Student", TinyStudent), patch.object(loop, "ImageFeatures", TinyEncoder):
            loop.run(args)
    finally:
        dist.destroy_process_group()


class PipelineTest(unittest.TestCase):
    def test_offline_study_train_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            args, report = toy_run(Path(d))
            self.assertEqual(len(report["rows"]), 6)
            with patch.object(loop, "Student", TinyStudent), patch.object(loop, "ImageFeatures", TinyEncoder):
                loop.run(args)
                saved = read(args.out / "last.pt")
                args.resume = True
                loop.run(args)
            self.assertEqual(saved["step"], 4)
            self.assertGreater(saved["adapter"]["b"].norm().item(), 0)
            logs = [json.loads(line) for line in (args.out / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(len(logs), 4)
            self.assertEqual(logs[-1]["cumulative_grad_images"], 16)
            self.assertEqual(logs[-1]["null_J"], report["selected"]["null_J"])

    def test_target_ess_keeps_reference_tilt(self):
        with tempfile.TemporaryDirectory() as d:
            args, _ = toy_run(Path(d))
            args.target_ess = .3
            with patch.object(loop, "Student", TinyStudent), patch.object(loop, "ImageFeatures", TinyEncoder):
                loop.run(args)
            logs = [json.loads(line) for line in (args.out / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(json.loads((args.out / "config.json").read_text())["target_ess"], .3)
            self.assertEqual(len({row["lambda"] for row in logs}), len(logs))  # lambda is re-set every step
            for row in logs:
                self.assertEqual(row["critic_solve_failed"], 0)
                self.assertLess(abs(row["ess_frac"] - .3), .15)
                self.assertIn("study_null_J", row)
                self.assertNotIn("null_J", row)

    @unittest.skipUnless(dist.is_gloo_available(), "PyTorch Gloo unavailable")
    def test_distributed_matches_single_on_same_global_batch(self):
        draw_rank = loop.sample_step

        def both_streams(n, population, seed, step, rank):
            streams = [draw_rank(n // 2, population, seed, step, r) for r in (0, 1)]
            return tuple(torch.cat(pieces) for pieces in zip(*streams))

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            args, _ = toy_run(root)
            store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False,
                                  timeout=timedelta(seconds=30), use_libuv=False)
            children = mp.spawn(train_worker, args=(args, store.port), nprocs=2, join=False)
            deadline = time.monotonic() + 75
            while not children.join(timeout=1):
                if time.monotonic() >= deadline:
                    for process in children.processes:
                        process.terminate()
                        process.join(5)
                    self.fail("Two local Gloo workers could not complete within 75 seconds")
            distributed = read(args.out / "last.pt")
            args.out = root / "single"
            with patch.object(loop, "Student", TinyStudent), patch.object(loop, "ImageFeatures", TinyEncoder), \
                    patch.object(loop, "sample_step", both_streams):
                loop.run(args)
            single = read(args.out / "last.pt")
            for name, weight in single["adapter"].items():
                torch.testing.assert_close(distributed["adapter"][name], weight, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(distributed["ids"], single["ids"])
            torch.testing.assert_close(distributed["beta"], single["beta"], rtol=1e-4, atol=1e-7)
