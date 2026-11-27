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


def read(path):
    import zipfile
    return torch.load(path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(path))
