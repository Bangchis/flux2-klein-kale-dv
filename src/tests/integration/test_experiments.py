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
    import batch_chart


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
        self.assertEqual(len(launcher.select("flux", "controls64")), 6)
        sample = [(str(i), i // 4) for i in range(8)]
        ids = choose(sample, 2, 7, classes=2)
        self.assertEqual([sample[i][1] for i in ids], [0, 0, 1, 1])

    def test_chart_priority_and_matched_budgets(self):
        cfg = yaml.safe_load((EXPERIMENTS / "icml2027.yaml").read_text())
        jobs = launcher.select("flux", "chart")
        self.assertEqual(launcher.select("flux", "p0"), jobs[:4])
        self.assertEqual(launcher.select("flux", "cross"), jobs[:2])
        self.assertEqual(launcher.select("flux", "middle"), jobs[2:4])
        self.assertEqual(launcher.select("flux", "anchors"), jobs[4:])
        self.assertEqual([(j.loss, j.k) for j in jobs], [
            ("irdm", 64), ("kale", 2048), ("irdm", 512), ("kale", 512), ("kale", 64), ("irdm", 2048)])
        self.assertFalse({j.name for j in jobs} & {j.name for j in launcher.grid("flux")})
        for j in jobs:
            self.assertEqual(launcher.select("flux", j.name), [j])
            cmd = launcher.command(j, self.root, cfg, self.root)
            self.assertEqual(cmd[4], "kale_matching.train.irdm")
            args = irdm.parse_args(cmd[5:])
            self.assertEqual(args.rollout * args.steps, 126976)
            self.assertEqual(args.steps // 2 % args.save_every, 0)
            self.assertEqual(args.balanced_fifo, j.loss == "kale")
            self.assertNotIn("--fd-stats", cmd)
        cfg["chart"]["save_every"][2048] = 8
        with self.assertRaisesRegex(ValueError, "Table 6"):
            launcher.command(jobs[1], self.root, cfg, self.root)

    def test_chart_evaluation_milestones(self):
        j = launcher.chart_grid()[1]
        run = self.root / j.name
        run.mkdir()
        (run / "config.json").write_text(json.dumps({"steps": 62}))
        for step in (8, 31, 62):
            (run / f"step-{step:06d}.pt").touch()
        for final, all_steps, expected in [(False, False, [31, 62]), (True, False, [62]), (False, True, [8, 31, 62])]:
            with patch.object(launcher.subprocess, "run") as call:
                launcher.evaluate(j, self.root, self.root, "val", [], final, all_steps)
            cmds = [item.args[0] for item in call.call_args_list]
            self.assertEqual([Path(c[c.index("--checkpoint") + 1]).name for c in cmds],
                             [f"step-{step:06d}.pt" for step in expected])

    def test_chart_preflight_checks_train_and_held_out_rows(self):
        from kale_matching.data.artifacts import digest, write
        panel = self.root / "panel"
        prompts = [{"caption": "fixture"}] * 100_000
        ref = dict(artifact_id="ref", manifest_hash=digest(prompts),
                   split=dict(train=list(range(92500)), val=list(range(92500, 95000))))
        meta = dict(config=dict(manifest_hash=digest(prompts)))
        write(panel / "pool.pt", dict(rows=torch.arange(92500)))
        write(self.root / "eval_reference.pt", ref)
        write(self.root / "eval_pool.pt", dict(artifact_id="ref"))
        with patch.object(launcher, "path", lambda root, var, default: root / default), \
                patch("kale_matching.data.cache.manifest", return_value=prompts):
            launcher.check_chart_data(self.root, panel, meta)
            ref["split"]["val"][0] = 0
            write(self.root / "eval_reference.pt", ref)
            with self.assertRaisesRegex(ValueError, "held-out"):
                launcher.check_chart_data(self.root, panel, meta)
            meta["config"]["manifest_hash"] = "wrong"
            with self.assertRaisesRegex(ValueError, "same manifest"):
                launcher.check_chart_data(self.root, panel, meta)

    def test_chart_fifo_overflow(self):
        # One rank holds four fresh rows. Each rank contributes its last two for a global FIFO of four.
        from kale_matching.train import panel_critic
        from kale_matching.train.buffer import Buffer
        fifo = Buffer(4, torch.zeros(4, 1), torch.zeros(4, dtype=torch.long))
        critic = SimpleNamespace(balanced=True, capacity=4, world=2, device="cpu", buffers={"e": fifo},
                                 _fit=lambda: None, logs=lambda: {})
        def gather(tensor, world):
            self.assertEqual(len(tensor), 2)
            return torch.cat([tensor, tensor + 4])
        with patch.object(panel_critic, "gather", gather):
            panel_critic.PanelCritic.refresh(critic, {"e": torch.arange(4.).view(-1, 1)}, torch.arange(4), step=1)
        self.assertEqual(fifo.ids.tolist(), [2, 3, 6, 7])
        self.assertEqual(fifo.z.flatten().tolist(), fifo.ids.tolist())

    def test_chart_history_and_provenance(self):
        history = batch_chart.historical_points()
        self.assertEqual(history[126976, "a30", 64][0], 187.)
        self.assertEqual(history[126976, "fresh", 2048][0], 1860.)
        self.assertNotIn((63488, "fresh", 2048), history)  # Only the joint run has that budget.
        with self.assertRaisesRegex(ValueError, "original December"):
            batch_chart.matched_rows([dict(artifact_id="rebuilt", panel_id="local")], [], True)
        rows, pairs = batch_chart.matched_rows([], [], True)
        self.assertEqual(sum(r["source"] == "pending" for r in rows[:6]), 4)
        self.assertTrue(all(p["kale_minus_irdm"] is None for p in pairs))
        pts = [dict(run="chart_a30_k64_s0", step=1984, fd_dinov2=10., gpu_hours=1)]
        rows, _ = batch_chart.matched_rows([], pts, True)
        self.assertEqual(rows[1]["source"], "measured")
        self.assertEqual(rows[1]["val_fd_dinov2"], 10.)

    def test_chart_report_and_conflicting_evaluations(self):
        import csv
        for i, j in enumerate(launcher.chart_grid()):
            run = self.root / j.name
            run.mkdir()
            n = launcher.CHART_IMAGES // j.k
            cfg = dict(**launcher.CHART_SETTINGS, loss=j.loss, seed=j.seed, rollout=j.k, lora=True,
                       steps=n, timestep=999, text_len=512, prompts=92500, battery_bf16=True,
                       reference="test-panel", encoders=launcher.CHART_ENCODERS)
            if j.loss == "kale":
                cfg.update(**launcher.CHART_FIFO, target_ess=.30)
            (run / "config.json").write_text(json.dumps(cfg))
            (run / "setup-000000.json").write_text(json.dumps(dict(
                train_row_hash="rows", gpu="fixture", panel_manifest_hash="same")))
            (run / "metrics.jsonl").write_text("".join(json.dumps(dict(
                step=s, seconds=1., skipped=False, gpu_hours=1., sample_hash=str(s))) + "\n" for s in range(1, n+1)))
            (run / f"step-{n:06d}.pt").touch()
            path = self.root / f"eval/{j.name}/val/step-{n:06d}/sample/metrics.json"
            path.parent.mkdir(parents=True)
            entry = dict(split="val", seed=0, gradient_images=n*j.k, gpu_hours=1., artifact_id="new",
                         manifest_hash="same", split_hash="val", n_eval=2500,
                         scores=dict(fd_dinov2=dict(value=float(i), n_images=2500)))
            path.write_text(json.dumps(entry))
        report.batch_report(self.root)
        dest = self.root / "reports/val/batch"
        with (dest / "paired_fd.csv").open() as file:
            pairs = list(csv.DictReader(file))
        self.assertEqual([p["kale_minus_irdm"] for p in pairs], ["4.0", "1.0", "-4.0", "", "", ""])
        self.assertTrue((dest / "fd_vs_batch.png").is_file())
        self.assertTrue((dest / "fd_vs_batch.pdf").is_file())
        path.write_text(json.dumps(dict(entry, split_hash="other")))
        with self.assertRaisesRegex(ValueError, "Different evaluation bank"):
            report.batch_report(self.root)
        path.write_text(json.dumps(entry))
        log = run / "metrics.jsonl"
        log.write_text(log.read_text().replace('"skipped": false', '"skipped": true', 1))
        with self.assertRaisesRegex(ValueError, "Skipped update"):
            report.batch_report(self.root)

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
