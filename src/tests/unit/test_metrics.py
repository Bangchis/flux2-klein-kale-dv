import unittest

import torch

from kale_matching.eval.metrics import paired_report, scores, summarize
from kale_matching.eval.prompts import hpd_split


class MetricTests(unittest.TestCase):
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

    def test_external_prompt_pairing_and_stratification(self):
        prompts = {group: [f"{group} item {i}" for i in range(240)] for group in "abcd"}
        val, test = (hpd_split(prompts, s, 0) for s in ("val", "test"))
        self.assertEqual(len(val), 400)
        self.assertFalse(set(val) & set(test))
        values = {"color": {"p": [1, 0, 1, 0]}, "position": {"q": [1, 1, 1, 1]}}
        self.assertEqual(summarize(values, 0, 0)["value"], .75)
        self.assertEqual(summarize(values, 20, 0, values)["ci95"], [0., 0.])
