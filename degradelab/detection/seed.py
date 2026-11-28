"""Reproducible random seed utilities for PyTorch detection experiments."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np

from degradelab.core.base import OptionalDependencyError


def _import_torch() -> Any:
    try:
        import torch as torch_mod
    except ImportError as exc:
        raise OptionalDependencyError(
            "PyTorch is not installed. Install detection dependencies with: "
            'pip install "degradelab[detection]"'
        ) from exc
    return torch_mod


def set_global_seed(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible detection runs."""
    if isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}.")

    torch_mod = _import_torch()

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch_mod.manual_seed(seed)
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(seed)

    if hasattr(torch_mod.backends, "cudnn"):
        torch_mod.backends.cudnn.deterministic = deterministic
        torch_mod.backends.cudnn.benchmark = not deterministic

    if deterministic and hasattr(torch_mod, "use_deterministic_algorithms"):
        # warn_only=True avoids crashing on ops without deterministic CUDA kernels while
        # still enforcing deterministic behavior where supported.
        torch_mod.use_deterministic_algorithms(True, warn_only=True)


def make_torch_generator(seed: int) -> Any:
    """Create a seeded ``torch.Generator`` for DataLoader shuffling."""
    torch_mod = _import_torch()
    gen = torch_mod.Generator()
    gen.manual_seed(int(seed))
    return gen


def seed_worker(worker_id: int) -> None:
    """Deterministic DataLoader worker initialization function."""
    del worker_id
    torch_mod = _import_torch()
    worker_seed = torch_mod.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
