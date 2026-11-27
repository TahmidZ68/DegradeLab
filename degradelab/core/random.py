"""Deterministic random seed management for reproducible image degradations."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


def derive_seed(*parts: str | int) -> int:
    """Derive a deterministic 64-bit non-negative integer seed from arbitrary parts.

    Uses SHA-256 rather than Python's built-in ``hash()`` so seeds remain
    identical across processes, platforms, and ``PYTHONHASHSEED`` values.
    """
    if not parts:
        raise ValueError("At least one seed component must be provided.")
    payload = ":".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def generate_entropy_seed() -> int:
    """Generate a fresh 64-bit integer seed from OS entropy."""
    entropy = np.random.SeedSequence().entropy
    if isinstance(entropy, int):
        return int(entropy & ((1 << 64) - 1))
    if entropy is not None and len(entropy) > 0:
        return int(entropy[0] & ((1 << 64) - 1))
    raise RuntimeError("Failed to obtain entropy from numpy.random.SeedSequence.")


def make_generator(seed: int | None = None) -> tuple[np.random.Generator, int]:
    """Create an isolated ``numpy.random.Generator`` (PCG64) and return its seed.

    Args:
        seed: Optional non-negative integer seed. If ``None``, draws fresh
            OS entropy and returns the realized seed so callers can record it.

    Returns:
        Tuple of ``(generator, realized_seed)``.
    """
    if isinstance(seed, bool):
        raise ValueError("Seed must be an integer or None, not bool.")
    if seed is None:
        realized = generate_entropy_seed()
    else:
        if seed < 0:
            raise ValueError(f"Seed must be non-negative, got {seed}.")
        realized = int(seed)
    return np.random.Generator(np.random.PCG64(realized)), realized


@dataclass(frozen=True)
class SeedManager:
    """Hierarchical deterministic seed manager for pipelines and datasets.

    Generates independent, reproducible per-image and per-step generators from
    a single ``base_seed`` without mutating global RNG state.
    """

    base_seed: int

    def __post_init__(self) -> None:
        if isinstance(self.base_seed, bool) or self.base_seed < 0:
            raise ValueError(f"base_seed must be a non-negative integer, got {self.base_seed!r}.")

    @classmethod
    def create(cls, seed: int | None = None) -> SeedManager:
        """Create a ``SeedManager`` using an explicit seed or fresh OS entropy."""
        _, realized = make_generator(seed)
        return cls(base_seed=realized)

    def seed_for_image(self, image_id: str | int) -> int:
        """Return a deterministic 64-bit seed for ``image_id``."""
        return derive_seed(self.base_seed, "image", str(image_id))

    def generator_for_image(self, image_id: str | int) -> tuple[np.random.Generator, int]:
        """Return an isolated generator and seed for ``image_id``."""
        return make_generator(self.seed_for_image(image_id))

    def generator_for_step(
        self,
        step_index: int,
        corruption_name: str,
        image_id: str | int = "default",
    ) -> tuple[np.random.Generator, int]:
        """Return an isolated generator and seed for a specific pipeline step."""
        if step_index < 0:
            raise ValueError(f"step_index must be non-negative, got {step_index}.")
        step_seed = derive_seed(
            self.base_seed,
            "image",
            str(image_id),
            "step",
            step_index,
            corruption_name,
        )
        return make_generator(step_seed)
