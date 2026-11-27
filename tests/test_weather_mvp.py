"""Tests for Fog and Rain weather corruptions used by Phase 3 profiles."""

from __future__ import annotations

import numpy as np
import pytest

from degradelab import InvalidParameterError, registry


@pytest.mark.parametrize("name", ["fog", "rain"])
@pytest.mark.parametrize("severity", [1, 2, 3, 4, 5])
def test_weather_preserves_shape_and_dtype(
    name: str,
    severity: int,
    rgb_uint8: np.ndarray,
    gray_uint8: np.ndarray,
    rgb_float32: np.ndarray,
) -> None:
    corr = registry.get(name)

    out_rgb = corr.apply(rgb_uint8, severity=severity, seed=42)
    assert out_rgb.shape == rgb_uint8.shape
    assert out_rgb.dtype == np.uint8

    out_gray = corr.apply(gray_uint8, severity=severity, seed=42)
    assert out_gray.shape == gray_uint8.shape
    assert out_gray.dtype == np.uint8

    out_f32 = corr.apply(rgb_float32, severity=severity, seed=42)
    assert out_f32.shape == rgb_float32.shape
    assert out_f32.dtype == np.float32
    assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 1.0


@pytest.mark.parametrize("name", ["fog", "rain"])
def test_weather_determinism(name: str, rgb_uint8: np.ndarray) -> None:
    corr = registry.get(name)
    out1 = corr.apply(rgb_uint8, severity=3, seed=99)
    out2 = corr.apply(rgb_uint8, severity=3, seed=99)
    out3 = corr.apply(rgb_uint8, severity=3, seed=100)
    np.testing.assert_array_equal(out1, out2)
    assert not np.array_equal(out1, out3)


def test_fog_reduces_contrast_with_severity(rgb_float32: np.ndarray) -> None:
    corr = registry.get("fog")
    stds = [float(np.std(corr.apply(rgb_float32, severity=s, seed=42))) for s in range(1, 6)]
    assert stds[0] < float(np.std(rgb_float32))
    assert stds == sorted(stds, reverse=True)


def test_rain_rmse_scales_with_severity(rgb_float32: np.ndarray) -> None:
    corr = registry.get("rain")
    rmses = [
        float(np.sqrt(np.mean((rgb_float32 - corr.apply(rgb_float32, severity=s, seed=42)) ** 2)))
        for s in range(1, 6)
    ]
    assert rmses[0] > 0.0
    assert rmses == sorted(rmses)


def test_weather_parameter_validation(rgb_uint8: np.ndarray) -> None:
    with pytest.raises(InvalidParameterError):
        registry.get("fog").apply(rgb_uint8, severity=1, params={"density": 1.2})
    with pytest.raises(InvalidParameterError):
        registry.get("fog").apply(rgb_uint8, severity=1, params={"airlight": -0.1})
    with pytest.raises(InvalidParameterError):
        registry.get("rain").apply(rgb_uint8, severity=1, params={"streak_length": 10})
    with pytest.raises(InvalidParameterError):
        registry.get("rain").apply(rgb_uint8, severity=1, params={"drop_density": -0.01})
