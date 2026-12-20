from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from kale_matching.data.check_features import reweight
from kale_matching.models.features import joint_features
from kale_matching.models.sampling import decode_grid, sample_one_step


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


    def test_one_step_uses_one_velocity_and_backpropagates_through_decode(self):
        velocity = torch.nn.Parameter(torch.tensor(.2))
        latent = torch.full((2, 1, 12), .4)
        transformer = Mock(config=SimpleNamespace(in_channels=12))
        transformer.side_effect = lambda hidden_states, **kwargs: (velocity * torch.ones_like(hidden_states),)
        vae = Mock(dtype=torch.float32, config=SimpleNamespace(batch_norm_eps=0.),
                   bn=SimpleNamespace(running_mean=torch.zeros(12), running_var=torch.ones(12)))
        vae.decode.side_effect = lambda raw, return_dict: (raw,)
        pipe = Mock(transformer=transformer, vae=vae, vae_scale_factor=1)
        pipe.encode_prompt.return_value = (torch.zeros(2, 1, 4), torch.zeros(2, 1))
        pipe.prepare_latents.return_value = (latent, torch.zeros(2, 1))

        pixels = sample_one_step(pipe, ["cat", "dog"], [31, 47], device=torch.device("cpu"),
                                 size=2, timestep=999, sigma=.5)

        transformer.assert_called_once()
        time = transformer.call_args.kwargs["timestep"]
        torch.testing.assert_close(time, torch.full((2,), .999, dtype=torch.float32))
        generators = pipe.prepare_latents.call_args.args[-1]
        self.assertEqual([g.initial_seed() for g in generators], [31, 47])
        torch.testing.assert_close(pixels, torch.full((2, 3, 2, 2), .65))
        pixels.mean().backward()
        torch.testing.assert_close(velocity.grad, torch.tensor(-.25))
