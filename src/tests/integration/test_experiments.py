"""CPU checks using real reference preparation, loss functions and trainer steps."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from kale_matching.data.artifacts import read
from kale_matching.data.imagenet import choose
from kale_matching.data.experiment import split
from kale_matching.models.transfer import SD35Student
from kale_matching.train import fd, irdm, temperature
from .test_irdm import args_for, critic_args, patched, tiny_reference, NAMES

EXPERIMENTS = Path(__file__).resolve().parents[3] / "experiments"
with patch.object(sys, "path", [str(EXPERIMENTS), *sys.path]):
    import run as launcher
    import report


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


class Controls(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        tiny_reference(self.root)
        for obj in patched():
            obj.start()
            self.addCleanup(obj.stop)

    def train(self, name, *opts, steps=3, resume=False):
        dest = self.root / name
        a = args_for(self.root, dest, steps, *opts)
        a.resume = resume
        irdm.run(a)
        return read(dest / "last.pt")

    def test_identical_replay_and_resume(self):
        opts = critic_args(self.root, "kale")
        full = self.train("adaptive", *opts)
        path = self.root / "adaptive/lambda_trace.jsonl"
        self.assertEqual([r["step"] for r in rows(path)], [0, 1, 2, 3])
        opts += ["--replay", str(path)]
        self.train("played", *opts, steps=1)
        result = self.train("played", *opts, resume=True)
        torch.testing.assert_close(result["adapter"]["w"], full["adapter"]["w"])
        for n in NAMES:
            torch.testing.assert_close(result["critic"]["beta"][n], full["critic"]["beta"][n])
        self.assertEqual([r["lambda"] for r in rows(self.root / "played/lambda_trace.jsonl")],
                         [r["lambda"] for r in rows(path)])
        with self.assertRaises(ValueError):
            temperature.load_schedule(path, NAMES, 4)
        path.write_text("\n".join(path.read_text().splitlines()[1:]))
        with self.assertRaises(ValueError):
            temperature.load_schedule(path, NAMES, 2)

    def test_fixed_trace_and_metrics(self):
        opts = critic_args(self.root, "kale")
        self.train("base", *opts, steps=1)
        initial = rows(self.root / "base/lambda_trace.jsonl")[0]["lambda"]
        self.train("fixed", *opts, "--fixed-factor", "3", steps=1)
        self.train("fixed", *opts, "--fixed-factor", "3", resume=True)
        for r in rows(self.root / "fixed/lambda_trace.jsonl"):
            self.assertEqual(r["lambda"], {n: initial[n] * 3 for n in NAMES})
            self.assertIsNone(r["target"])
        metrics = rows(self.root / "fixed/metrics.jsonl")
        self.assertEqual(metrics[-1]["calibration_s"], 0.)
        self.assertGreater(metrics[0]["images_s"], 0.)
        self.assertEqual(metrics[0]["by_rank"][0]["seconds"], metrics[0]["seconds"])
        self.assertNotIn("allocated_gib", metrics[0])
        self.assertEqual(metrics[0]["sample_hash"], rows(self.root / "base/metrics.jsonl")[0]["sample_hash"])

    def test_fd_resume_prefill_and_gradients(self):
        stats = self.root / "fd.pt"
        fd.precompute(self.root, self.root / "shards", NAMES, stats)
        args = ["--lora", "--loss", "fd", "--fd-stats", str(stats), "--fd-prefill", "8"]
        full = self.train("fd", *args)
        self.train("part", *args, steps=1)
        part = self.train("part", *args, resume=True)
        torch.testing.assert_close(full["adapter"]["w"], part["adapter"]["w"])
        for n in NAMES:
            torch.testing.assert_close(full["fd_state"][n], part["fd_state"][n])
        self.assertGreater(rows(self.root / "fd/metrics.jsonl")[0]["grad_norm"], 0.)
        x = torch.randn(8, 3, dtype=torch.double, requires_grad=True)
        ref = fd.reference(fd.moments(torch.randn(9, 3)), 1e-5)
        self.assertTrue(torch.autograd.gradcheck(lambda z: fd.frechet(fd.moments(z), ref, 1e-5), (x,)))
        self.assertAlmostEqual(fd.frechet(fd.moments(x), fd.reference(fd.moments(x), 1e-5), 1e-5).item(), 0.)

    def test_grid_and_pilot(self):
        cfg = yaml.safe_load((EXPERIMENTS / "icml2027.yaml").read_text())
        for domain, count in (("flux", 19), ("sd35", 3), ("imagenet", 3)):
            jobs = launcher.grid(domain)
            self.assertEqual(len(set(j.name for j in jobs)), count)
            for j in jobs:
                cmd = launcher.command(j, self.root, cfg, self.root)
                a = irdm.parse_args(cmd[5:])
                self.assertEqual(a.steps * a.rollout, cfg[domain]["images"])
                self.assertEqual(a.rollout % (a.microbatch * cfg["world"]), 0)
                self.assertEqual(a.lora, domain != "imagenet")
        self.assertEqual(len(launcher.select("flux", "efficiency")), 12)
        self.assertEqual(len(launcher.select("flux", "p0")), 6)
        sample = [(str(i), i // 4) for i in range(8)]
        ids = choose(sample, 2, 7, classes=2)
        self.assertEqual([sample[i][1] for i in ids], [0, 0, 1, 1])

    def test_disjoint_metadata_and_wrong_sd_layout(self):
        path = self.root / "teacher.jsonl"
        path.write_text("".join(json.dumps(dict(caption=f"prompt {i}", image=f"{i}.png")) + "\n"
                                for i in range(12)))
        opts = SimpleNamespace(domain="sd35", manifest=path, root=self.root, seed=0,
                               holdout=2, external_prompts=[])
        split(opts)
        bank = read(self.root / "eval_reference.pt")
        self.assertEqual(len(bank["captions"]), 6)
        self.assertEqual(bank["artifact_id"], read(self.root / "eval_pool.pt")["artifact_id"])
        path.write_text(json.dumps(dict(caption="a", layout="flux_tokens")))
        with self.assertRaisesRegex(ValueError, "RGB"):
            split(opts)

    def test_sd35_uses_its_own_vae_and_differentiable_euler_step(self):
        student = SD35Student.__new__(SD35Student)
        student.device = torch.device("cpu")
        gain = torch.tensor(.1, requires_grad=True)

        class Net:
            config = SimpleNamespace(in_channels=3)
            dtype = torch.float32

            def __call__(self, **kwargs):
                self.z = kwargs["hidden_states"]
                self.t = kwargs["timestep"]
                return (gain * self.z,)

        student.net = Net()
        vae = SimpleNamespace(dtype=torch.float32, config=SimpleNamespace(scaling_factor=2., shift_factor=.05),
                              decode=lambda z, **kw: (z,))
        student.pipe = SimpleNamespace(vae=vae, vae_scale_factor=128,
                                       encode_prompt=lambda **kw: (None, None, None, None))
        x = student(["red", "blue"], [0, 1])
        torch.testing.assert_close(x, (student.net.z * .9 / 4 + .525).clamp(0, 1))
        self.assertTrue((student.net.t == 1000.).all())
        self.assertGreater(torch.autograd.grad(x.square().sum(), gain)[0].abs().item(), 0)

    def test_report_checks_pairing(self):
        job = launcher.SOURCE
        self.train(job, *critic_args(self.root, "kale"))
        for name in (job, "flux_fifo_k64_s0"):
            if name != job:
                self.train(name, *critic_args(self.root, "mmd"))
            config = self.root / name / "config.json"
            data = json.loads(config.read_text())
            data["rollout"] = 64
            config.write_text(json.dumps(data))
        metrics = self.root / f"eval/{job}/val/step-000003/sample/metrics.json"
        metrics.parent.mkdir(parents=True)
        metrics.write_text(json.dumps(dict(split="val", seed=0, gradient_images=192, gpu_hours=0,
                                          scores=dict(fd_dinov2=dict(value=7)))))
        summary, pts, trace = report.collect(self.root, "flux", "val")
        self.assertEqual(len(pts), 1)
        self.assertEqual(len(trace), 8)
        self.assertEqual(summary[0]["fd_dinov2"], 7)
        self.assertEqual(summary[2]["status"], "missing")
        dest = self.root / "reports"
        report.report(self.root, "flux", "val", dest)
        self.assertEqual(len((dest / "efficiency.csv").read_text().splitlines()), 13)
        self.assertEqual(len((dest / "table4.csv").read_text().splitlines()), 10)
        self.assertTrue((dest / "lambda_e1.png").exists())
        self.assertTrue((dest / "fd_cost.png").exists())
        log = self.root / "flux_fifo_k64_s0/metrics.jsonl"
        log.write_text(log.read_text().replace("sample_hash\": \"", "sample_hash\": \"bad"))
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            report.collect(self.root, "flux", "val")
