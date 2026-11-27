"""Shared pytest fixtures for DegradeLab tests."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rgb_uint8() -> np.ndarray:
    """Deterministic 64x64x3 uint8 synthetic test image with edges and gradients."""
    y = np.linspace(0, 255, 64, dtype=np.float32)[:, None]
    x = np.linspace(0, 255, 64, dtype=np.float32)[None, :]
    r = np.broadcast_to(x, (64, 64))
    g = np.broadcast_to(y, (64, 64))
    b = 0.5 * (r + g)
    img = np.stack([r, g, b], axis=-1).astype(np.uint8)
    # Add high-frequency square pattern for blur/resolution/compression tests
    img[16:48, 16:48] = [240, 30, 120]
    img[24:40, 24:40] = [20, 220, 200]
    return np.ascontiguousarray(img)


@pytest.fixture
def gray_uint8(rgb_uint8: np.ndarray) -> np.ndarray:
    """Deterministic 64x64 uint8 grayscale test image."""
    gray = (
        0.299 * rgb_uint8[:, :, 0]
        + 0.587 * rgb_uint8[:, :, 1]
        + 0.114 * rgb_uint8[:, :, 2]
    )
    return np.rint(gray).astype(np.uint8)


@pytest.fixture
def rgb_float32(rgb_uint8: np.ndarray) -> np.ndarray:
    """Deterministic 64x64x3 float32 test image normalized in [0.0, 1.0]."""
    return (rgb_uint8.astype(np.float32) / 255.0).copy()
