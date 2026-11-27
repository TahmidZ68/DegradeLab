"""Tests for Phase 2 MVP corruptions: contracts, determinism, and measurable severity."""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image

import degradelab
from degradelab import InvalidParameterError, registry

MVP_CORRUPTIONS = [
    "gaussian_noise",
    "poisson_noise",
    "gaussian_blur",
    "motion_blur",
    "low_light",
    "jpeg_compression",
    "resolution_downscale",
]


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


def _laplacian_variance(img: np.ndarray) -> float:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
    return float(np.var(lap))


def test_mvp_corruptions_registered() -> None:
    assert degradelab.__version__ == "0.1.0"
    names = registry.list_names()
    for name in MVP_CORRUPTIONS:
        assert name in names


@pytest.mark.parametrize("name", MVP_CORRUPTIONS)
@pytest.mark.parametrize("severity", [1, 2, 3, 4, 5])
def test_mvp_preserves_shape_and_dtype(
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


@pytest.mark.parametrize("name", ["gaussian_noise", "poisson_noise", "motion_blur"])
def test_stochastic_corruptions_are_seed_deterministic(
    name: str,
    rgb_uint8: np.ndarray,
) -> None:
    corr = registry.get(name)
    out1 = corr.apply(rgb_uint8, severity=3, seed=123)
    out2 = corr.apply(rgb_uint8, severity=3, seed=123)
    out3 = corr.apply(rgb_uint8, severity=3, seed=456)

    np.testing.assert_array_equal(out1, out2)
    assert not np.array_equal(out1, out3)


def test_gaussian_and_poisson_noise_rmse_monotonicity(rgb_float32: np.ndarray) -> None:
    for name in ("gaussian_noise", "poisson_noise"):
        corr = registry.get(name)
        rmses = [
            _rmse(rgb_float32, corr.apply(rgb_float32, severity=sev, seed=42))
            for sev in range(1, 6)
        ]
        assert rmses == sorted(rmses)
        assert rmses[-1] > rmses[0] * 2.0


def test_gaussian_and_motion_blur_reduce_high_frequency_energy(rgb_float32: np.ndarray) -> None:
    clean_var = _laplacian_variance(rgb_float32)

    g_blur = registry.get("gaussian_blur")
    g_vars = [
        _laplacian_variance(g_blur.apply(rgb_float32, severity=sev, seed=1))
        for sev in range(1, 6)
    ]
    assert g_vars[0] < clean_var
    assert g_vars == sorted(g_vars, reverse=True)

    m_blur = registry.get("motion_blur")
    m_vars = [
        _laplacian_variance(
            m_blur.apply(rgb_float32, severity=sev, params={"angle": 0.0})
        )
        for sev in range(1, 6)
    ]
    assert m_vars[0] < clean_var
    assert m_vars == sorted(m_vars, reverse=True)


def test_low_light_reduces_mean_luminance_monotonically(rgb_float32: np.ndarray) -> None:
    corr = registry.get("low_light")
    clean_mean = float(np.mean(rgb_float32))
    means = [float(np.mean(corr.apply(rgb_float32, severity=sev))) for sev in range(1, 6)]
    assert means[0] < clean_mean
    assert means == sorted(means, reverse=True)


def test_jpeg_compression_artifacts_scale_with_severity(rgb_uint8: np.ndarray) -> None:
    corr = registry.get("jpeg_compression")
    schedule = corr.severity_schedule()

    encoded_sizes: list[int] = []
    rmses: list[float] = []
    pil_img = Image.fromarray(rgb_uint8, mode="RGB")
    for sev in range(1, 6):
        quality = int(schedule[sev].params["quality"])
        buf = BytesIO()
        pil_img.save(buf, format="JPEG", quality=quality)
        encoded_sizes.append(len(buf.getvalue()))
        rmses.append(_rmse(rgb_uint8, corr.apply(rgb_uint8, severity=sev)))

    assert rmses[0] > 0.0
    assert rmses[-1] > rmses[0]
    assert encoded_sizes == sorted(encoded_sizes, reverse=True)
    assert encoded_sizes[-1] < encoded_sizes[0]


def test_resolution_downscale_behavior(rgb_uint8: np.ndarray) -> None:
    corr = registry.get("resolution_downscale")
    clean_var = _laplacian_variance(rgb_uint8)
    vars_by_sev = [
        _laplacian_variance(corr.apply(rgb_uint8, severity=sev))
        for sev in range(1, 6)
    ]
    assert vars_by_sev[0] < clean_var
    assert vars_by_sev == sorted(vars_by_sev, reverse=True)

    down_only = corr.apply(
        rgb_uint8,
        severity=4,
        params={"preserve_dimensions": False},
    )
    assert down_only.shape == (16, 16, 3)


def test_mvp_parameter_validation(rgb_uint8: np.ndarray) -> None:
    with pytest.raises(InvalidParameterError):
        registry.get("gaussian_noise").apply(rgb_uint8, severity=1, params={"std": -0.1})
    with pytest.raises(InvalidParameterError):
        registry.get("poisson_noise").apply(rgb_uint8, severity=1, params={"peak_photons": 0.0})
    with pytest.raises(InvalidParameterError):
        registry.get("gaussian_blur").apply(rgb_uint8, severity=1, params={"sigma": -1.0})
    with pytest.raises(InvalidParameterError):
        registry.get("motion_blur").apply(rgb_uint8, severity=1, params={"kernel_size": 4})
    with pytest.raises(InvalidParameterError):
        registry.get("low_light").apply(
            rgb_uint8, severity=1, params={"exposure_factor": 0.0}
        )
    with pytest.raises(InvalidParameterError):
        registry.get("jpeg_compression").apply(rgb_uint8, severity=1, params={"quality": 101})
    with pytest.raises(InvalidParameterError):
        registry.get("resolution_downscale").apply(
            rgb_uint8, severity=1, params={"down_interpolation": "invalid"}
        )
