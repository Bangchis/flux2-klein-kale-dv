"""Atomic artifact I/O and reproducible hashes for data and adapter weights."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def tensor_hash(t):
    t = t.detach().cpu().contiguous()
    h = hashlib.sha256(str((tuple(t.shape), t.dtype)).encode())
    h.update(memoryview(t.view(torch.uint8).numpy()).cast("B"))
    return h.hexdigest()


def adapter_hash(state):
    return digest({n: tensor_hash(v) for n, v in sorted(state.items())})


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    os.close(fd)
    try:
        if path.suffix == ".pt":
            torch.save(value, temp)
        else:
            Path(temp).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
                                  encoding="utf-8")
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


class SafetensorsShard:
    """Load each tensor of a .safetensors shard on first use; unused keys never enter memory."""
    def __init__(self, path):
        from safetensors import safe_open
        self.path, self.loaded = str(path), {}
        with safe_open(self.path, "pt") as f:
            self.names = set(f.keys())

    def __contains__(self, key):
        return key in self.names

    def __getitem__(self, key):
        if key not in self.loaded:
            from safetensors import safe_open
            with safe_open(self.path, "pt") as f:
                self.loaded[key] = f.get_tensor(key)
        return self.loaded[key]


def read(path):
    import zipfile
    if Path(path).suffix == ".safetensors":
        return SafetensorsShard(path)
    return torch.load(path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(path))
