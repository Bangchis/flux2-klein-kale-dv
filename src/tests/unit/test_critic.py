import math
import unittest

import torch
from torch.nn import functional as F

from kale_matching.kernel import Kernel, build_kernel
from kale_matching.models.features import joint_features
from kale_matching.train.critic import ess_lambda, solve
from kale_matching.train.losses import critic_objective, student_loss
from kale_matching.train.study import select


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
        auto, = torch.autograd.grad(critic_objective(b, m, k.ref, lam), b)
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

    def test_ess_lambda_hits_target(self):
        scores = self.k.ref @ solve(self.k, self.m, math.inf).beta
        for target in (.05, .3, .8):
            w = torch.softmax(scores / ess_lambda(scores, target), 0)
            self.assertAlmostEqual((len(w) * w.square().sum()).reciprocal().item(), target, places=4)

    def test_fallback_retains_last_accepted(self):
        prev = solve(self.k, self.m, math.inf).beta
        result = solve(self.k, self.m, .001, previous=prev, max_iter=1)
        self.assertEqual(result.metrics["critic_solve_failed"], 1)
        torch.testing.assert_close(prev, result.beta)

    def test_student_gradient_and_text_stop(self):
        x = self.z[:8].clone().requires_grad_()
        b = torch.randn_like(self.m).requires_grad_()
        student_loss(self.k, x, b, local_batch_size=len(x)).backward()
        self.assertGreater(x.grad.norm().item(), 0)
        self.assertIsNone(b.grad)
        text = torch.randn(8, 4, requires_grad=True)
        joint_features([x], text).sum().backward()
        self.assertIsNone(text.grad)

    def test_selection_prefers_both_correlations_then_smallest_lambda(self):
        rows = [dict(capacity=n, **{"lambda": lam}, corr_fake=cf, corr_teacher=ct)
                for n, lam, cf, ct in [(4, .1, .99, .1), (8, .2, .9, .9), (4, .2, .9, .9)]]
        row, flag = select(rows)
        self.assertEqual((row["capacity"], row["lambda"], flag), (4, .2, False))
        self.assertTrue(select(rows[:1])[1])
