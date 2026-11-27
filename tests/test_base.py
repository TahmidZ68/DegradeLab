"""Tests for BaseCorruption contract, image validation, and provenance metadata."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from degradelab.core.base import (
    BaseCorruption,
    InvalidImageError,
    InvalidParameterError,
    InvalidSeverityError,
)
from degradelab.core.config import SeveritySpec


class _DummyOffsetCorruption(BaseCorruption):
    name = "dummy_offset"
    category = "test"
    description = "Adds deterministic random offset bounded by scale."

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            lvl: SeveritySpec(
                level=lvl,
                params={"scale": 0.02 * lvl},
                calibration_note=f"Level {lvl}",
            )
            for lvl in range(1, 6)
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        scale = float(params["scale"])
        if scale < 0.0:
            raise InvalidParameterError("scale must be >= 0")
        return {"scale": scale}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        delta = rng.uniform(-params["scale"], params["scale"], size=image.shape).astype(np.float32)
        return np.clip(image + delta, 0.0, 1.0)


def test_preserves_shapes_and_dtypes(
    rgb_uint8: np.ndarray,
    gray_uint8: np.ndarray,
    rgb_float32: np.ndarray,
) -> None:
    corr = _DummyOffsetCorruption()

    out_rgb = corr.apply(rgb_uint8, severity=2, seed=10)
    assert out_rgb.shape == rgb_uint8.shape
    assert out_rgb.dtype == np.uint8

    out_gray = corr.apply(gray_uint8, severity=2, seed=10)
    assert out_gray.shape == gray_uint8.shape
    assert out_gray.dtype == np.uint8

    out_f32 = corr.apply(rgb_float32, severity=2, seed=10)
    assert out_f32.shape == rgb_float32.shape
    assert out_f32.dtype == np.float32
    assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 1.0

    # Singleton channel (H, W, 1) and RGBA (H, W, 4)
    gray_3d = gray_uint8[:, :, np.newaxis]
    out_gray_3d = corr.apply(gray_3d, severity=2, seed=10)
    assert out_gray_3d.shape == gray_3d.shape

    rgba = np.dstack([rgb_uint8, np.full((64, 64), 128, dtype=np.uint8)])
    out_rgba = corr.apply(rgba, severity=3, seed=10)
    assert out_rgba.shape == rgba.shape
    np.testing.assert_array_equal(out_rgba[:, :, 3], rgba[:, :, 3])


def test_deterministic_seed_and_metadata(rgb_uint8: np.ndarray) -> None:
    corr = _DummyOffsetCorruption()
    res1 = corr.apply_with_metadata(rgb_uint8, severity=4, seed=77, image_id="sample_01")
    res2 = corr.apply_with_metadata(rgb_uint8, severity=4, seed=77, image_id="sample_01")

    np.testing.assert_array_equal(res1.image, res2.image)
    assert res1.metadata.image_id == "sample_01"
    assert res1.metadata.base_seed == 77
    assert res1.metadata.original_shape == rgb_uint8.shape
    assert len(res1.metadata.transformations) == 1
    assert res1.metadata.transformations[0].corruption == "dummy_offset"
    assert res1.metadata.transformations[0].severity == 4
    assert res1.metadata.transformations[0].params == {"scale": 0.08}


def test_invalid_inputs_raise_explicit_errors(rgb_uint8: np.ndarray) -> None:
    corr = _DummyOffsetCorruption()

    with pytest.raises(InvalidSeverityError):
        corr.apply(rgb_uint8, severity=0)
    with pytest.raises(InvalidSeverityError):
        corr.apply(rgb_uint8, severity=6)
    with pytest.raises(InvalidSeverityError):
        corr.apply(rgb_uint8, severity=True)

    with pytest.raises(InvalidParameterError):
        corr.apply(rgb_uint8, severity=1, params={"scale": -0.5})
    with pytest.raises(InvalidParameterError):
        corr.apply(rgb_uint8, severity=1, params={"unknown": 1})

    with pytest.raises(InvalidImageError):
        corr.apply(np.array([]))
    with pytest.raises(InvalidImageError):
        corr.apply(np.zeros((16, 16, 2), dtype=np.uint8))
    with pytest.raises(InvalidImageError):
        corr.apply(np.full((16, 16, 3), 255.0, dtype=np.float32))
    with pytest.raises(InvalidImageError):
        corr.apply(np.full((16, 16, 3), np.nan, dtype=np.float32))
