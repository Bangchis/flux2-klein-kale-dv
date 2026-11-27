import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from data import digest, write
from eval_panel import evaluate, paired_report, scores
from check_features import reweight
from kale import joint_features
from models import decode_grid
from prompt_panel import hpd_split, summarize


class MetricTests(unittest.TestCase):
    def test_external_prompt_pairing_and_stratification(self):
        prompts = {group: [f"{group} item {i}" for i in range(240)] for group in "abcd"}
        val, test = (hpd_split(prompts, s, 0) for s in ("val", "test"))
        self.assertEqual(len(val), 400)
        self.assertFalse(set(val) & set(test))
        values = {"color": {"p": [1, 0, 1, 0]}, "position": {"q": [1, 1, 1, 1]}}
        self.assertEqual(summarize(values, 0, 0)["value"], .75)
        self.assertEqual(summarize(values, 20, 0, values)["ci95"], [0., 0.])

    def test_evaluation_regenerates_same_images_and_scores(self):
        class Fixture:
            def __init__(self, label, pool, device):
                self.identity, self.hours, self.grad_images = "fixture", 0., 0
            def generate(self, captions, seeds):
                return torch.stack([torch.rand((3, 8, 8), generator=torch.Generator().manual_seed(i))
                                    for i in seeds])
            def reference(self, rows, root):
                return self.generate([], [int(r["caption"]) + 100 for r in rows])

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [dict(caption=str(i)) for i in range(12)]
            manifest = root / "index.jsonl"
            manifest.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            write(root / "ref.pt", dict(artifact_id="ref", manifest_hash=digest(rows), split={"val": list(range(12))}))
            write(root / "pool.pt", dict(artifact_id="ref", pool_id="p"))
            a = SimpleNamespace(split="val", reference=root / "ref.pt", pool=root / "pool.pt",
                manifest=manifest, device="cpu", seed=0, checkpoint="initial", batch=4, compare=[],
                bootstrap=8, geneval=None, hpd=None, diversity=False)
            reports, images = [], []
            with patch("eval_panel.Images", Fixture), patch("eval_panel.dino_embedder",
                    return_value=lambda rgb: rgb.mean(dim=(2, 3))):
                for run_id in ("first", "second"):
                    a.out = root / run_id
                    evaluate(a)
                    reports.append(next(a.out.rglob("metrics.json")).read_text())
                    images.append([p.read_bytes() for p in sorted(a.out.rglob("*.png"))])
            self.assertEqual(reports[0], reports[1])
            self.assertEqual(len(images[0]), 12)
            self.assertEqual(images[0], images[1])

    def test_dino_scores_and_paired_bootstrap(self):
        rng = torch.Generator().manual_seed(210)
        x = torch.randn(24, 5, generator=rng, dtype=torch.float64)
        y = x + .5
        self.assertAlmostEqual(scores(x, y)[0].item(), 1.25, places=10)
        ids = [f"p{i // 2}" for i in range(24)]
        first = paired_report(x, y, ids, 20, 0, x)
        self.assertEqual(first, paired_report(x, y, ids, 20, 0, x))
        for metric in first.values():
            self.assertEqual(metric["n_prompts"], 12)
            self.assertEqual(metric["ci95"], [0., 0.])
            self.assertEqual(metric["value"], 0.)

    def test_shuffle_preserves_feature_blocks(self):
        rng = torch.Generator().manual_seed(20)
        blocks = [torch.randn(30, 4, generator=rng) for _ in range(3)]
        txt = torch.randn(30, 7, generator=rng)
        z = joint_features(blocks, txt)
        order = torch.randperm(len(z), generator=rng)
        torch.testing.assert_close(reweight(z, 7, .5, order), joint_features(blocks, txt[order], .5))

    def test_flux_unpack_and_gradient(self):
        class VAE:
            dtype = torch.float32
            bn = type("BN", (), dict(running_mean=torch.zeros(12), running_var=torch.ones(12)))()
            config = type("Config", (), dict(batch_norm_eps=0.))()
            def decode(self, z, return_dict):
                return (z,)
        x = torch.linspace(-.75, .75, 1 * 3 * 6 * 8).reshape(1, 3, 6, 8)
        packed = x.reshape(1, 3, 3, 2, 4, 2).permute(0, 1, 3, 5, 2, 4).reshape(1, 12, 3, 4)
        packed.requires_grad_()
        rgb = decode_grid(VAE(), packed)
        torch.testing.assert_close(rgb, x * .5 + .5)
        rgb.sum().backward()
        torch.testing.assert_close(packed.grad, torch.full_like(packed, .5))
