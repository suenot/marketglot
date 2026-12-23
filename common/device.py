from __future__ import annotations

import torch


def pick_device(name: str = "auto") -> str:
    """Return ``name``, or the best available device for "auto": MPS, CUDA, CPU."""
    if name != "auto":
        return name
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
