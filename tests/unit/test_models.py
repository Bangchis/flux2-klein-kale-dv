import unittest

import torch

from kale_dv.data.check_features import reweight
from kale_dv.models.features import joint_features
from kale_dv.models.student import decode_grid


class ModelTests(unittest.TestCase):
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
