from datetime import timedelta
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn import functional as F

from kale_matching.data.artifacts import read, write
from kale_matching.train import irdm

torch.set_num_threads(1)
NAMES = ["e1", "e2"]


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(3)
        self.w = nn.Parameter(torch.eye(4) + .1 * torch.randn(4, 4))


class TinyStudent:
    def __init__(self, device, **kw):
        self.net = TinyNet()

    def parameters(self):
        return list(self.net.parameters())

    def adapter_state(self):
        return {"w": self.net.w.detach().clone()}

    def load_adapter(self, state):
        with torch.no_grad():
            self.net.w.copy_(state["w"])

    def __call__(self, captions, seeds):
        x = torch.stack([torch.randn(4, generator=torch.Generator().manual_seed(int(s) % 2**31)) for s in seeds])
        return torch.tanh(x @ self.net.w)


class TinyBattery:
    names = NAMES

    def __call__(self, x):
        return {"e1": x[:, :3] * 2, "e2": F.softplus(x)}


def tiny_reference(root):
    """Bundles over 30 manifest rows, plus the panel shard (rows stored reversed) they were built from."""
    from rdm.compare.reference_math import build_nystrom_reference
    torch.manual_seed(11)
    tau = F.normalize(torch.randn(30, 2), dim=1)
    phis = [torch.randn(30, 3) + .5, torch.rand(30, 4)]
    write(root / "pool.pt", dict(rows=torch.arange(30), captions=[f"c{i}" for i in range(30)], tau=tau))
    flip = torch.arange(29, -1, -1)
    write(root / "shards" / "shard_00of01.pt", dict(indices=flip, text=tau[flip],
                                                    image={n: phi[flip] for n, phi in zip(NAMES, phis)}))
    for name, phi in zip(NAMES, phis):
        sigma = 0.6
        b = build_nystrom_reference(torch.cat([phi, sigma * tau], 1), sigma, n_landmarks=8, fit_n=30,
                                    kmeans_iters=3, krr_n=30)
        b.update(beta=sigma)
        write(root / f"{name}_joint_M8.pt", b)
    return tau, phis


def args_for(root, out, steps, *extra):
    return irdm.parse_args(["--reference", str(root), "--out", str(out), "--rollout", "8", "--microbatch", "2",
                            "--steps", str(steps), "--save-every", "1", "--landmarks", "8", "--lr", "1e-2",
                            "--clip", "1e9", "--grad-divisor", "4", "--device", "cpu", *extra])


def critic_args(root, loss):
    return ["--loss", loss, "--lora", "--capacity", "8", "--shards", str(root / "shards")]


def patched():
    return (patch.object(irdm, "Student", TinyStudent),
            patch.object(irdm, "irdm_battery", lambda device, bf16, names=None: TinyBattery()))


def worker(rank, root, port, extra):
    store = dist.TCPStore("127.0.0.1", port, is_master=False, timeout=timedelta(seconds=30), use_libuv=False)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    s, b = patched()
    try:
        with patch.dict(os.environ, RANK=str(rank), WORLD_SIZE="2"), s, b, \
                patch.object(torch.cuda, "current_stream", lambda: type("S", (), {"synchronize": lambda self: 0})()):
            irdm.run(args_for(root, root / "dist", 2, *extra))
    finally:
        dist.destroy_process_group()


class IrdmPaperTest(unittest.TestCase):
    def test_gradient_is_full_batch_over_divisor(self):
        from rdm.train.joint_objective import JointObjective
        from rdm.train.references import load_reference_packs
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tiny_reference(root)
            s, b = patched()
            with s, b:
                irdm.run(args_for(root, root / "run", 1))
            refs = load_reference_packs({n: str(root / f"{n}_joint_M8.pt") for n in NAMES}, device="cpu")
            pool = read(root / "pool.pt")
            joint = JointObjective(pool["tau"], {n: r.beta for n, r in refs.items()})
            student = TinyStudent("cpu")
            ids, seeds = irdm.sample_step(8, 30, 0, 1, 0)
            loss, _ = irdm.irdm_loss(refs, joint.apply(TinyBattery()(student(None, seeds)), ids))
            grad, = torch.autograd.grad(loss, student.net.w)
            grad = grad / 4
            row = __import__("json").loads((root / "run" / "metrics.jsonl").read_text().splitlines()[0])
            self.assertAlmostEqual(row["loss"], loss.item(), places=5)
            self.assertAlmostEqual(row["grad_norm"], grad.norm().item(), places=5)
            opt = torch.optim.AdamW([student.net.w], lr=1e-2, betas=(.9, .95), weight_decay=0.)
            student.net.w.grad = grad
            opt.step()
            saved = read(root / "run" / "last.pt")
            torch.testing.assert_close(saved["transformer"]["w"], student.net.w.detach())
            self.assertEqual(saved["images_with_grad"], 8)

    def test_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tiny_reference(root)
            s, b = patched()
            with s, b:
                irdm.run(args_for(root, root / "a", 3))
                irdm.run(args_for(root, root / "b", 2))
                resumed = args_for(root, root / "b", 3)
                resumed.resume = True
                irdm.run(resumed)
            a, b = read(root / "a" / "last.pt"), read(root / "b" / "last.pt")
            self.assertEqual(b["step"], 3)
            torch.testing.assert_close(a["transformer"]["w"], b["transformer"]["w"], rtol=0, atol=0)
            self.assertEqual(len((root / "b" / "metrics.jsonl").read_text().splitlines()), 3)
            self.assertEqual(read(root / "b" / "step-000002.pt")["transformer"]["w"].dtype, torch.bfloat16)
            self.assertEqual(sorted(p.name for p in (root / "b").glob("opt-*")), ["opt-rank0-000003.pt"])

    @unittest.skipUnless(dist.is_gloo_available(), "PyTorch Gloo unavailable")
    def test_zero_two_ranks_match_single_on_same_rollout(self):
        draw = irdm.sample_step

        def both_streams(n, population, seed, step, rank):
            return tuple(torch.cat(p) for p in zip(*[draw(n // 2, population, seed, step, r) for r in (0, 1)]))

        for loss in ("irdm", "kale", "fd"):
            with self.subTest(loss=loss), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                tiny_reference(root)
                extra = [] if loss == "irdm" else critic_args(root, loss)
                if loss == "fd":
                    from kale_matching.train.fd import precompute
                    precompute(root, root / "shards", NAMES, root / "stats.pt")
                    extra = ["--loss", "fd", "--lora", "--fd-prefill", "8", "--fd-stats", str(root / "stats.pt")]
                store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False,
                                      timeout=timedelta(seconds=30), use_libuv=False)
                children = mp.spawn(worker, args=(root, store.port, extra), nprocs=2, join=False)
                deadline = time.monotonic() + 90
                while not children.join(timeout=1):
                    if time.monotonic() >= deadline:
                        for p in children.processes:
                            p.terminate()
                        self.fail("Gloo workers did not finish")
                s, b = patched()
                # Rank r draws rows [r*4, r*4+4) of the global rollout; the single run concatenates both streams.
                # With the KALE loss, e1's critic is solved on rank 0 and e2's on rank 1.
                with s, b, patch.object(irdm, "sample_step", both_streams):
                    irdm.run(args_for(root, root / "single", 2, *extra))
                key = "transformer" if loss == "irdm" else "adapter"
                dist_last, single_last = read(root / "dist" / "last.pt"), read(root / "single" / "last.pt")
                torch.testing.assert_close(dist_last[key]["w"], single_last[key]["w"], rtol=1e-5, atol=1e-6)
                if loss == "kale":
                    for n in NAMES:
                        torch.testing.assert_close(dist_last["critic"]["beta"][n], single_last["critic"]["beta"][n],
                                                   rtol=1e-5, atol=1e-9)
                self.assertEqual(sorted(p.name for p in (root / "dist").glob("opt-*")),
                                 ["opt-rank0-000002.pt", "opt-rank1-000002.pt"])

class PaperKernelCriticTest(unittest.TestCase):
    def test_paper_kernel_reproduces_bundle_attraction(self):
        from rdm.compare.kernels import gamma_from_sigma
        from rdm.compare.nystrom import nystrom_attraction
        from rdm.train.references import load_reference_packs
        from kale_matching.data.panel_reference import image_rows, load_shards, shard_positions
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tau, phis = tiny_reference(root)
            refs = load_reference_packs({n: str(root / f"{n}_joint_M8.pt") for n in NAMES}, device="cpu")
            shards = load_shards(root / "shards")
            positions = shard_positions(shards, torch.arange(30))
            g = torch.randn(5, 6)
            for n, phi in zip(NAMES, phis):
                r = refs[n]
                rows = torch.cat([image_rows(shards, positions, n), r.beta * tau], 1)
                torch.testing.assert_close(rows, torch.cat([phi, r.beta * tau], 1))
                kernel = irdm.paper_kernel(r, rows)
                x = g[:, :rows.shape[1]].double()
                # Witness of the reference mean = the paper's per-sample Nystrom attraction k(g, Z) . alpha.
                paper = torch.stack([nystrom_attraction(v[None].float(), r.Z, r.Z2, r.alpha, gamma_from_sigma(r.sigma))
                                     for v in x])
                torch.testing.assert_close(kernel.score(x, kernel.mean).float(), paper, rtol=1e-4, atol=1e-6)
                with self.assertRaises(ValueError):
                    irdm.paper_kernel(r, torch.cat([phi, r.beta * tau.flip(0)], 1))

    def test_mmd_first_step_is_self_normalized_witness(self):
        from rdm.train.joint_objective import JointObjective
        from rdm.train.references import load_reference_packs
        from kale_matching.train.buffer import Buffer
        from kale_matching.train.critic import fit_critic
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tau, phis = tiny_reference(root)
            s, b = patched()
            with s, b:
                irdm.run(args_for(root, root / "run", 1, *critic_args(root, "mmd")))
            refs = load_reference_packs({n: str(root / f"{n}_joint_M8.pt") for n in NAMES}, device="cpu")
            joint = JointObjective(tau, {n: r.beta for n, r in refs.items()})
            student = TinyStudent("cpu")

            def draw(step):
                ids, seeds = irdm.sample_step(8, 30, 0, step, 0)
                return ids, joint.apply(TinyBattery()(student(None, seeds)), ids)

            (ids0, prefill), (_, fresh) = draw(0), draw(1)
            loss = 0.
            for n, phi in zip(NAMES, phis):
                kernel = irdm.paper_kernel(refs[n], torch.cat([phi, refs[n].beta * tau], 1))
                fit = fit_critic(kernel, Buffer(8, prefill[n].detach(), ids0, kernel=kernel),
                                 {"lambda": None, "reference_mode": "global", "max_iter": 1000})
                # lambda = inf: J = MMD^2 / 2 between the prefill FIFO and the reference.
                self.assertAlmostEqual(fit.metrics["critic_J"], .5 * (kernel.features(prefill[n].detach()).mean(0)
                                                                      - kernel.mean).square().sum().item())
                loss = loss + kernel.score(fresh[n], fit.beta).sum() / (abs(fit.metrics["critic_J"]) + 1e-7) / 8
            grad, = torch.autograd.grad(loss, student.net.w)
            grad = grad / 4
            row = __import__("json").loads((root / "run" / "metrics.jsonl").read_text().splitlines()[0])
            self.assertAlmostEqual(row["loss"], loss.item(), places=6)
            self.assertAlmostEqual(row["grad_norm"], grad.norm().item(), places=6)
            self.assertIsNone(row["lambda/e1"])
            opt = torch.optim.AdamW([student.net.w], lr=1e-2, betas=(.9, .95), weight_decay=0.)
            student.net.w.grad = grad
            opt.step()
            saved = read(root / "run" / "step-000001.pt")
            torch.testing.assert_close(saved["adapter"]["w"], student.net.w.detach())
            self.assertNotIn("transformer", saved)

    def test_kale_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tiny_reference(root)
            extra = critic_args(root, "kale")
            s, b = patched()
            with s, b:
                irdm.run(args_for(root, root / "a", 3, *extra))
                irdm.run(args_for(root, root / "b", 2, *extra))
                resumed = args_for(root, root / "b", 3, *extra)
                resumed.resume = True
                irdm.run(resumed)
            a, b = read(root / "a" / "last.pt"), read(root / "b" / "last.pt")
            torch.testing.assert_close(a["adapter"]["w"], b["adapter"]["w"], rtol=1e-6, atol=1e-8)
            for n in NAMES:
                torch.testing.assert_close(a["critic"]["z"][n], b["critic"]["z"][n], rtol=0, atol=0)
                torch.testing.assert_close(a["critic"]["beta"][n], b["critic"]["beta"][n], rtol=1e-6, atol=1e-10)
            rows = [__import__("json").loads(line) for line in (root / "b" / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["step"] for r in rows], [1, 2, 3])
            for r in rows:
                for n in NAMES:
                    self.assertEqual(r[f"critic_solve_failed/{n}"], 0)
                    self.assertGreater(r[f"lambda/{n}"], 0)
                    self.assertGreater(r[f"critic_J/{n}"], 0)


if __name__ == "__main__":
    unittest.main()
