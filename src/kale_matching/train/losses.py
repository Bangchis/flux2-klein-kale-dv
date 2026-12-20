"""KALE-Matching critic objective and the student's loss on fresh samples."""
import math

import torch


def critic_objective(beta, fake_mean, ref, lam):
    """In whitened coordinates, beta=C.T@alpha and ||h||^2=beta.T@beta."""
    scores = ref @ beta
    if lam == math.inf:
        normalizer = scores.mean()
    else:
        normalizer = lam * (torch.logsumexp(scores / lam, dim=0) - math.log(len(ref)))
    return fake_mean @ beta - normalizer - 0.5 * beta.square().sum()


def student_loss(kernel, embeddings, beta, *, local_batch_size):
    """Weight each image equally across all microbatches on this rank."""
    return kernel.score(embeddings, beta).sum() / local_batch_size
