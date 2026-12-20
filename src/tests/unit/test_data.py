import unittest
from unittest.mock import Mock

import torch

from kale_matching.data.cache import prompt_id, split_rows
from kale_matching.data.panel_reference import shard_positions
from kale_matching.train.buffer import Buffer
from kale_matching.train.step import sample_step


class DataTests(unittest.TestCase):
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

    def test_panel_disallows_missing_manifest_rows(self):
        shards = [{"indices": torch.tensor([2, 0])}]
        torch.testing.assert_close(shard_positions(shards, torch.tensor([0, 2])), torch.tensor([1, 0]))
        with self.assertRaisesRegex(ValueError, "Missing"):
            shard_positions(shards, torch.tensor([0, 1]))

    def test_fifo_pairs_and_rank_streams(self):
        kernel = Mock(features=torch.square)
        fifo = Buffer(4, torch.arange(4)[:, None], torch.arange(4), kernel=kernel)
        for n in (2, 3, 7):
            ids = torch.arange(20, 20 + n)
            fifo.append(ids[:, None], ids)
            torch.testing.assert_close(fifo.z[:, 0], fifo.ids)
            torch.testing.assert_close(fifo.feature_sum, kernel.features(fifo.z).sum(0))
        a = sample_step(64, 10000, 0, 2, 0)
        b = sample_step(64, 10000, 0, 2, 1)
        self.assertFalse(torch.equal(a[0], b[0]))
        self.assertFalse(torch.equal(a[1], b[1]))
        self.assertTrue(torch.equal(a[1], sample_step(64, 10000, 0, 2, 0)[1]))


class SafetensorsTests(unittest.TestCase):
    def test_reads_one_key_lazily(self):
        import tempfile
        from pathlib import Path
        from safetensors.torch import save_file
        from kale_matching.data.artifacts import read
        from kale_matching.data.cache import teacher_input
        with tempfile.TemporaryDirectory() as d:
            x = torch.randn(3, 128, 2, 2)
            save_file(dict(x_T=x, big=torch.zeros(3, 9)), str(Path(d) / "s.safetensors"))
            shard = read(Path(d) / "s.safetensors")
            self.assertIn("big", shard)
            torch.testing.assert_close(shard["x_T"], x)
            self.assertNotIn("big", shard.loaded)
            kind, row = teacher_input(dict(shard="s.safetensors", key="x_T", index=2, layout="flux_grid"), Path(d))
            self.assertEqual(kind, "flux_grid")
            torch.testing.assert_close(row, x[2])
