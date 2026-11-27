import json
import math
import os
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn import functional as F

from critic_study import select, study
from data import prompt_id, read, split_rows, write
from kale import Buffer, Kernel, build_kernel, joint_features, objective, solve
from pool import adapter_hash
from prepare import make_bank
from train import run, sample_step

torch.set_num_threads(1)


class CriticTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.z = F.normalize(torch.randn(50, 7), dim=1)
        self.art = build_kernel(self.z, landmarks=9)
        self.k = Kernel(self.art)
        self.m = self.k.features(-self.z[:14]).mean(0)

    def test_stationarity_against_autograd_and_mmd_limit(self):
        k, m = self.k, self.m
        b = (.1 * torch.randn_like(m)).requires_grad_()
        lam = .07
        auto, = torch.autograd.grad(objective(b, m, k.ref, lam), b)
        analytic = m - torch.softmax(k.ref @ b / lam, 0) @ k.ref - b
        torch.testing.assert_close(auto, analytic)
        fit = solve(k, m, lam)
        self.assertLessEqual(fit.metrics["stationarity"], fit.metrics["stationarity_threshold"])
        exact = solve(k, m, math.inf)
        raw_delta = k.C @ (m - k.mean)
        alpha = torch.linalg.solve(self.art["K_LL"], raw_delta)
        torch.testing.assert_close(k.alpha(exact.beta), alpha)
        self.assertAlmostEqual(exact.metrics["critic_J"], (.5 * raw_delta @ alpha).item())
        torch.testing.assert_close(k.score(self.z, exact.beta), self.art["K_RL"] @ alpha)
        s = (k.ref @ exact.beta).std().item()
        large = solve(k, m, 1e3 * s)
        self.assertGreater(F.cosine_similarity(k.alpha(large.beta), alpha, dim=0).item(), .99)
        self.assertGreater(raw_delta.norm().item(), fit.metrics["stationarity_threshold"])
        self.assertEqual(solve(k, k.mean, lam).beta.abs().max().item(), 0.)
        null = solve(k, k.mean, math.inf)
        self.assertEqual(null.metrics["critic_J"], 0.)
        torch.testing.assert_close(k.score(self.z, null.beta), torch.zeros_like(k.ref[:, 0]))

    def test_fallback_retains_last_accepted(self):
        prev = solve(self.k, self.m, math.inf).beta
        result = solve(self.k, self.m, .001, previous=prev, max_iter=1)
        self.assertEqual(result.metrics["critic_solve_failed"], 1)
        torch.testing.assert_close(prev, result.beta)

    def test_student_gradient_and_text_stop(self):
        x = self.z[:8].clone().requires_grad_()
        b = torch.randn_like(self.m).requires_grad_()
        self.k.score(x, b).mean().backward()
        self.assertGreater(x.grad.norm().item(), 0)
        self.assertIsNone(b.grad)
        text = torch.randn(8, 4, requires_grad=True)
        joint_features([x], text).sum().backward()
        self.assertIsNone(text.grad)

    def test_fifo_pairs_and_rank_streams(self):
        fifo = Buffer(4, torch.arange(4)[:, None], torch.arange(4))
        for n in (2, 3, 7):
            ids = torch.arange(20, 20 + n)
            fifo.append(ids[:, None], ids)
            torch.testing.assert_close(fifo.z[:, 0], fifo.ids)
        a = sample_step(64, 10000, 0, 2, 0)
        b = sample_step(64, 10000, 0, 2, 1)
        self.assertFalse(torch.equal(a[0], b[0]))
        self.assertFalse(torch.equal(a[1], b[1]))
        self.assertTrue(torch.equal(a[1], sample_step(64, 10000, 0, 2, 0)[1]))

    def test_prompt_group_and_overlap(self):
        c = ["White  CAT", "white cat"] + [f"prompt {i}" for i in range(20)]
        splits = split_rows(c, holdout=3)
        groups = [{prompt_id(c[i]) for i in ids} for ids in splits.values()]
        for i, group in enumerate(groups):
            for other in groups[i + 1:]:
                self.assertFalse(group & other)
        with self.assertRaisesRegex(ValueError, "overlap"):
            split_rows(c, holdout=3, external=[c[splits["train"][0]]])
        with self.assertRaisesRegex(ValueError, "Raw caption"):
            split_rows(["", *c], holdout=3)

    def test_selection_prefers_both_correlations_then_smallest_lambda(self):
        rows = [dict(capacity=n, **{"lambda": lam}, corr_fake=cf, corr_teacher=ct)
                for n, lam, cf, ct in [(4, .1, .99, .1), (8, .2, .9, .9), (4, .2, .9, .9)]]
        row, flag = select(rows)
        self.assertEqual((row["capacity"], row["lambda"], flag), (4, .2, False))
        self.assertTrue(select(rows[:1])[1])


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
            clip=1., reference_mode="global", resume=False)
    return args, report


def train_worker(rank, args, port):
    store = dist.TCPStore("127.0.0.1", port, is_master=False, timeout=timedelta(seconds=30),
                          use_libuv=False)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        with patch.dict(os.environ, RANK=str(rank), WORLD_SIZE="2"), \
                patch("train.Student", TinyStudent), patch("train.ImageFeatures", TinyEncoder):
            run(args)
    finally:
        dist.destroy_process_group()


class PipelineTest(unittest.TestCase):
    def test_offline_study_train_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            args, report = toy_run(Path(d))
            self.assertEqual(len(report["rows"]), 6)
            with patch("train.Student", TinyStudent), patch("train.ImageFeatures", TinyEncoder):
                run(args)
                saved = read(args.out / "last.pt")
                args.resume = True
                run(args)
            self.assertEqual(saved["step"], 4)
            self.assertGreater(saved["adapter"]["b"].norm().item(), 0)
            logs = [json.loads(line) for line in (args.out / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(len(logs), 4)
            self.assertEqual(logs[-1]["cumulative_grad_images"], 16)
            self.assertEqual(logs[-1]["null_J"], report["selected"]["null_J"])

    @unittest.skipUnless(dist.is_gloo_available(), "PyTorch Gloo unavailable")
    def test_distributed_matches_single_on_same_global_batch(self):
        def both_streams(n, population, seed, step, rank):
            streams = [sample_step(n // 2, population, seed, step, r) for r in (0, 1)]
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
            with patch("train.Student", TinyStudent), patch("train.ImageFeatures", TinyEncoder), \
                    patch("train.sample_step", both_streams):
                run(args)
            single = read(args.out / "last.pt")
            for name, weight in single["adapter"].items():
                torch.testing.assert_close(distributed["adapter"][name], weight, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(distributed["ids"], single["ids"])
            torch.testing.assert_close(distributed["beta"], single["beta"], rtol=1e-4, atol=1e-7)
