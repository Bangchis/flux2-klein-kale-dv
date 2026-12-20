"""Per-rank end-to-end times and PyTorch allocator peaks, including asymmetric critic owners."""
from contextlib import contextmanager
import time

import torch
import torch.distributed as dist


class Meter:
    def __init__(self, device, world):
        self.device, self.world = device, world
        self.gpu = device.type == "cuda"
        self.reset()

    def sync(self):
        if self.gpu:
            torch.cuda.synchronize(self.device)

    def reset(self):
        self.sync()
        if self.gpu:
            torch.cuda.reset_peak_memory_stats(self.device)
        self.events = []
        self.start = time.perf_counter()

    @contextmanager
    def phase(self, label):
        # Use events so microbatch boundaries do not impose extra host barriers.
        if self.gpu:
            left, right = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            left.record()
        else:
            left = time.perf_counter()
        yield
        if self.gpu:
            right.record()
        else:
            right = time.perf_counter()
        self.events.append((label, left, right))

    def finish(self, **extra):
        self.sync()
        data = dict(seconds=time.perf_counter() - self.start, **extra)
        if self.gpu:
            data.update(allocated_gib=torch.cuda.max_memory_allocated(self.device) / 2**30,
                        reserved_gib=torch.cuda.max_memory_reserved(self.device) / 2**30)
        for key, left, right in self.events:
            elapsed = left.elapsed_time(right) / 1000 if self.gpu else right - left
            data[key] = data.get(key, 0.) + elapsed
        keys = sorted(data)
        local = torch.tensor([data[k] for k in keys], device=self.device, dtype=torch.float64)
        ranks = [local]
        if self.world > 1:
            ranks = [torch.empty_like(local) for _ in range(self.world)]
            dist.all_gather(ranks, local)
        values = [dict(zip(keys, t.tolist())) for t in ranks]
        return dict(by_rank=values, **{k: max(row[k] for row in values) for k in keys})
