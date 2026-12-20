import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from kale_matching.data.artifacts import digest, write
from kale_matching.data.cache import prompt_id
from kale_matching.eval import panel


class EvaluationTests(unittest.TestCase):
    def test_score_test_split_and_collect_from_cli(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            repo = Path(__file__).resolve().parents[2]
            rows = [dict(caption=f"prompt {i}") for i in range(12)]
            test_ids = list(range(6, 12))
            index = root / "index.jsonl"
            index.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            write(root / "ref.pt", dict(artifact_id="ref", manifest_hash=digest(rows),
                  split={"val": list(range(6)), "test": test_ids}))
            write(root / "pool.pt", dict(artifact_id="ref", pool_id="pool"))
            # Reuse an existing teacher feature cache, as for rescoring a finished run.
            cache = root / "eval" / digest(["ref", "pool", "teacher25", "test", 0])
            features = torch.arange(18, dtype=torch.float32).reshape(6, 3)
            write(cache / "dinov2.pt", dict(generated=features, teacher=features, indices=test_ids,
                  ids=[prompt_id(rows[i]["caption"]) for i in test_ids], artifact_id="ref", seed=0, split="test"))

            cmd = [sys.executable, "-m", "kale_matching.eval", "--checkpoint", "teacher25", "--split", "test",
                   "--reference", str(root / "ref.pt"), "--pool", str(root / "pool.pt"),
                   "--manifest", str(index), "--device", "cpu", "--bootstrap", "0", "--out", str(root / "eval")]
            subprocess.run(cmd, cwd=repo, stdout=subprocess.PIPE, check=True)
            report = cache / "metrics.json"
            self.assertEqual(json.loads(report.read_text())["teacher_floor"]["n_per_side"], 3)
            table = root / "comparison.csv"
            subprocess.run([sys.executable, "-m", "kale_matching.eval.collect", str(report), "--out", str(table)],
                           cwd=repo, check=True)
            with table.open(newline="") as f:
                results = list(csv.DictReader(f))
            self.assertEqual({row["split"] for row in results}, {"test"})
            self.assertEqual({row["metric"] for row in results}, {"fd_dinov2", "kid_dinov2"})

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
            with patch.object(panel, "Images", Fixture), patch.object(panel, "dino_embedder",
                    return_value=lambda rgb: rgb.mean(dim=(2, 3))):
                for run_id in ("first", "second"):
                    a.out = root / run_id
                    panel.evaluate(a)
                    reports.append(next(a.out.rglob("metrics.json")).read_text())
                    images.append([p.read_bytes() for p in sorted(a.out.rglob("*.png"))])
            self.assertEqual(reports[0], reports[1])
            self.assertEqual(len(images[0]), 12)
            self.assertEqual(images[0], images[1])
