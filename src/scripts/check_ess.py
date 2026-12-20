"""CPU counterexample to inferring the MMD gradient from near-uniform reference weights."""
import math

import torch
from torch.nn.functional import cosine_similarity

from kale_matching.kernel import Kernel, build_kernel
from kale_matching.train.critic import solve


def main():
    reference = torch.tensor([[1., 0.], [-1., 0.], [0., .1], [0., -.1]], dtype=torch.float64)
    kernel = Kernel(build_kernel(reference, landmarks=4, seed=0))
    shift = reference.new_tensor([.005, .001])
    mean = kernel.features(reference + shift).mean(0)
    probes = (reference - shift).requires_grad_()
    dv = solve(kernel, mean, .00495)
    mmd = solve(kernel, mean, math.inf)

    def feature_gradient(fit):
        loss = kernel.score(probes, fit.beta).mean()
        return torch.autograd.grad(loss, probes)[0].flatten()

    g_dv, g_mmd = feature_gradient(dv), feature_gradient(mmd)
    print(f"DV ESS fraction       {dv.metrics['ess_frac']:.6f}")
    print(f"Witness cosine       {cosine_similarity(dv.beta, mmd.beta, dim=0):.6f}")
    print(f"Gradient cosine      {cosine_similarity(g_dv, g_mmd, dim=0):.6f}")
    print(f"Gradient norm ratio  {g_dv.norm() / g_mmd.norm():.6f}")


if __name__ == "__main__":
    main()
