"""Reproducibility helpers: fixed seeds, deterministic CUDA kernels, GPU requirement.

Import this module before anything initializes CUDA (it sets CUBLAS_WORKSPACE_CONFIG).
"""
from __future__ import annotations

import os
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (torch.cuda.is_available() is False).")
    return torch.device("cuda")
