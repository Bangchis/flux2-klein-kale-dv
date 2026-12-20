"""Global FIFO of paired features with an incremental sum for critic fitting."""
import torch

from kale_matching.kernel import feature_bank


class Buffer:
    """FIFO of joint embeddings and corresponding train-reference row indices."""
    def __init__(self, capacity, z, ids, *, kernel=None, cursor=0):
        if capacity < 1 or len(z) < capacity or len(z) != len(ids):
            raise ValueError("Prefill requires at least capacity paired rows")
        self.capacity = capacity
        self.z = z[-capacity:].detach().clone()
        self.ids = ids[-capacity:].detach().clone()
        self.cursor = cursor
        self.kernel = kernel
        self.feature_sum = feature_bank(kernel, self.z).sum(0) if kernel is not None else None

    @torch.no_grad()
    def append(self, z, ids):
        if len(z) != len(ids):
            raise ValueError("Feature and reference-index counts differ")
        n = self.capacity
        if len(z) >= n:
            if self.kernel is not None:
                self.feature_sum = feature_bank(self.kernel, z[-n:]).sum(0)
            self.z.copy_(z[-n:])
            self.ids.copy_(ids[-n:])
            self.cursor = 0
            return
        pos = (torch.arange(len(z), device=self.z.device) + self.cursor) % n
        if self.kernel is not None:
            removed = self.kernel.features(self.z[pos])
            self.feature_sum += (self.kernel.features(z) - removed).sum(0)
        self.z[pos] = z.detach().to(self.z)
        self.ids[pos] = ids.to(self.ids)
        self.cursor = (self.cursor + len(z)) % n
