"""Tests for Phase 6 extended corruptions across all 7 categories."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from degradelab import InvalidParameterError, InvalidSeverityError, registry

ALL_EXPECTED_CORRUPTIONS = [
    # Noise (6)
    "gaussian_noise",
    "poisson_noise",
    "salt_and_pepper_noise",
    "impulse_noise",
    "speckle_noise",
    "sensor_noise",
    # Blur (5)
    "gaussian_blur",
    "motion_blur",
    "defocus_blur",
    "zoom_blur",
    "median_blur",
    # Lighting (8)
    "low_light",
    "brightness",
    "contrast",
    "gamma_distortion",
    "overexposure",
    "uneven_illumination",
    "shadow_simulation",
    "lens_flare",
    # Weather (5)
    "fog",
    "haze",
    "rain",
    "snow",
    "frost",
    # Digital (5)
    "jpeg_compression",
    "pixelation",
    "color_quantization",
    "posterization",
    "bit_depth_reduction",
    # Spatial (4)
    "affine_transform",
    "perspective_transform",
    "elastic_transform",
    "random_occlusion",
    # Resolution (1)
    "resolution_downscale",
]

EXTENDED_NEW_CORRUPTIONS = [
    "salt_and_pepper_noise",
    "impulse_noise",
    "speckle_noise",
    "sensor_noise",
    "defocus_blur",
    "zoom_blur",
    "median_blur",
    "brightness",
    "contrast",
    "gamma_distortion",
    "overexposure",
    "uneven_illumination",
    "shadow_simulation",
    "lens_flare",
    "haze",
    "snow",
    "frost",
    "pixelation",
    "color_quantization",
    "posterization",
    "bit_depth_reduction",
    "affine_transform",
    "perspective_transform",
    "elastic_transform",
    "random_occlusion",
]

STOCHASTIC_EXTENDED = [
    "salt_and_pepper_noise",
    "impulse_noise",
    "speckle_noise",
    "sensor_noise",
    "uneven_illumination",
    "shadow_simulation",
    "lens_flare",
    "snow",
    "frost",
    "affine_transform",
    "perspective_transform",
    "elastic_transform",
    "random_occlusion",
]


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


def _laplacian_var(img: np.ndarray) -> float:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return float(np.var(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)))


def test_all_34_corruptions_and_7_categories_registered() -> None:
    assert registry.list_categories() == [
        "blur",
        "digital",
        "lighting",
        "noise",
        "resolution",
        "spatial",
        "weather",
    ]
    assert sorted(registry.list_names()) == sorted(ALL_EXPECTED_CORRUPTIONS)
    assert len(registry) == 34


@pytest.mark.parametrize("name", EXTENDED_NEW_CORRUPTIONS)
@pytest.mark.parametrize("severity", [1, 3, 5])
def test_extended_shape_dtype_rgba_and_provenance(
    name: str,
    severity: int,
    rgb_uint8: np.ndarray,
    gray_uint8: np.ndarray,
    rgb_float32: np.ndarray,
) -> None:
    corr = registry.get(name)

    res_rgb = corr.apply_with_metadata(rgb_uint8, severity=severity, seed=42, image_id="x")
    assert res_rgb.image.shape == rgb_uint8.shape
    assert res_rgb.image.dtype == np.uint8
    assert res_rgb.metadata.transformations[0].corruption == name
    assert res_rgb.metadata.transformations[0].severity == severity
    assert res_rgb.metadata.transformations[0].schedule_type == "degradelab"

    out_gray = corr.apply(gray_uint8, severity=severity, seed=42)
    assert out_gray.shape == gray_uint8.shape
    assert out_gray.dtype == np.uint8

    out_f32 = corr.apply(rgb_float32, severity=severity, seed=42)
    assert out_f32.shape == rgb_float32.shape
    assert out_f32.dtype == np.float32
    assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 1.0

    rgba = np.dstack([rgb_uint8, np.full((64, 64), 200, dtype=np.uint8)])
    out_rgba = corr.apply(rgba, severity=severity, seed=42)
    assert out_rgba.shape == rgba.shape
    if not corr.transforms_alpha:
        np.testing.assert_array_equal(out_rgba[:, :, 3], rgba[:, :, 3])


@pytest.mark.parametrize("name", STOCHASTIC_EXTENDED)
def test_extended_stochastic_determinism(name: str, rgb_uint8: np.ndarray) -> None:
    corr = registry.get(name)
    out1 = corr.apply(rgb_uint8, severity=3, seed=77)
    out2 = corr.apply(rgb_uint8, severity=3, seed=77)
    out3 = corr.apply(rgb_uint8, severity=3, seed=88)
    np.testing.assert_array_equal(out1, out2)
    assert not np.array_equal(out1, out3)


@pytest.mark.parametrize("name", EXTENDED_NEW_CORRUPTIONS)
def test_extended_small_images_supported(name: str) -> None:
    corr = registry.get(name)
    tiny_1x1 = np.array([[[120, 80, 200]]], dtype=np.uint8)
    tiny_4x4 = np.full((4, 4, 3), 128, dtype=np.uint8)
    assert corr.apply(tiny_1x1, severity=2, seed=1).shape == (1, 1, 3)
    assert corr.apply(tiny_4x4, severity=2, seed=1).shape == (4, 4, 3)


def test_extended_noise_monotonicity(rgb_float32: np.ndarray) -> None:
    for name in ("salt_and_pepper_noise", "impulse_noise", "speckle_noise", "sensor_noise"):
        corr = registry.get(name)
        rmses = [
            _rmse(rgb_float32, corr.apply(rgb_float32, severity=s, seed=42))
            for s in range(1, 6)
        ]
        assert rmses[0] > 0.0
        assert rmses == sorted(rmses)


def test_extended_blur_attenuation(rgb_float32: np.ndarray) -> None:
    clean_var = _laplacian_var(rgb_float32)
    for name in ("defocus_blur", "zoom_blur"):
        corr = registry.get(name)
        vars_s = [_laplacian_var(corr.apply(rgb_float32, severity=s, seed=42)) for s in range(1, 6)]
        assert vars_s[0] < clean_var
        assert vars_s == sorted(vars_s, reverse=True)

    # Median blur attenuates fine pixel-scale texture/impulses and diverges from original
    median = registry.get("median_blur")
    med_rmses = [_rmse(rgb_float32, median.apply(rgb_float32, severity=s)) for s in range(1, 6)]
    assert med_rmses[0] > 0.0
    assert med_rmses == sorted(med_rmses)

    textured = registry.get("gaussian_noise").apply(rgb_float32, severity=3, seed=42)
    assert _laplacian_var(median.apply(textured, severity=5)) < _laplacian_var(textured)


def test_extended_lighting_properties(rgb_float32: np.ndarray) -> None:
    bright_means = [
        float(np.mean(registry.get("brightness").apply(rgb_float32, severity=s)))
        for s in range(1, 6)
    ]
    assert bright_means == sorted(bright_means)
    assert bright_means[-1] > bright_means[0]

    dark_out = registry.get("brightness").apply(
        rgb_float32, severity=3, params={"direction": "darken"}
    )
    assert float(np.mean(dark_out)) < float(np.mean(rgb_float32))

    contrast_stds = [
        float(np.std(registry.get("contrast").apply(rgb_float32, severity=s)))
        for s in range(1, 6)
    ]
    assert contrast_stds == sorted(contrast_stds, reverse=True)

    gamma_means = [
        float(np.mean(registry.get("gamma_distortion").apply(rgb_float32, severity=s)))
        for s in range(1, 6)
    ]
    assert gamma_means == sorted(gamma_means, reverse=True)

    over_means = [
        float(np.mean(registry.get("overexposure").apply(rgb_float32, severity=s)))
        for s in range(1, 6)
    ]
    assert over_means == sorted(over_means)


def test_extended_weather_and_digital_properties(
    rgb_uint8: np.ndarray,
    rgb_float32: np.ndarray,
) -> None:
    haze_stds = [
        float(np.std(registry.get("haze").apply(rgb_float32, severity=s))) for s in range(1, 6)
    ]
    assert haze_stds == sorted(haze_stds, reverse=True)

    snow_rmses = [
        _rmse(rgb_float32, registry.get("snow").apply(rgb_float32, severity=s, seed=42))
        for s in range(1, 6)
    ]
    assert snow_rmses == sorted(snow_rmses)

    frost_stds = [
        float(np.std(registry.get("frost").apply(rgb_float32, severity=s, seed=42)))
        for s in range(1, 6)
    ]
    assert frost_stds[-1] < frost_stds[0]

    # Block-exact pixelation factors (2, 4, 8) scale RMSE monotonically on 64x64 grid;
    # severity 5 (block_size=12) yields larger RMSE than severity 1 (block_size=2) and
    # produces constant mosaic blocks.
    pix = registry.get("pixelation")
    exact_rmses = [
        _rmse(rgb_float32, pix.apply(rgb_float32, severity=1, params={"block_size": b}))
        for b in (2, 4, 8)
    ]
    assert exact_rmses[0] > 0.0
    assert exact_rmses == sorted(exact_rmses)
    assert _rmse(rgb_float32, pix.apply(rgb_float32, severity=5)) > _rmse(
        rgb_float32, pix.apply(rgb_float32, severity=1)
    )
    pix_s5 = pix.apply(rgb_uint8, severity=5)
    assert int(np.ptp(pix_s5[:5, :5])) == 0

    for name in ("color_quantization", "posterization", "bit_depth_reduction"):
        corr = registry.get(name)
        s1_unique = len(np.unique(corr.apply(rgb_uint8, severity=1, seed=42)))
        s5_unique = len(np.unique(corr.apply(rgb_uint8, severity=5, seed=42)))
        assert s5_unique < s1_unique

    dithered = registry.get("bit_depth_reduction").apply(
        rgb_uint8, severity=5, seed=42, params={"dither": True}
    )
    assert dithered.shape == rgb_uint8.shape


def test_extended_spatial_occlusion_and_validation(rgb_uint8: np.ndarray) -> None:
    occ = registry.get("random_occlusion")
    img_white = np.full((64, 64, 3), 255, dtype=np.uint8)
    zero_counts = [
        int(np.sum(occ.apply(img_white, severity=s, seed=42) == 0)) for s in (1, 5)
    ]
    assert zero_counts[0] > 0
    assert zero_counts[1] > zero_counts[0]

    # Invalid severities & parameter boundaries
    with pytest.raises(InvalidSeverityError):
        registry.get("defocus_blur").apply(rgb_uint8, severity=0)
    with pytest.raises(InvalidParameterError):
        registry.get("salt_and_pepper_noise").apply(rgb_uint8, severity=1, params={"amount": 1.5})
    with pytest.raises(InvalidParameterError):
        registry.get("median_blur").apply(rgb_uint8, severity=1, params={"kernel_size": 4})
    with pytest.raises(InvalidParameterError):
        registry.get("contrast").apply(rgb_uint8, severity=1, params={"pivot_mode": "invalid"})
    with pytest.raises(InvalidParameterError):
        registry.get("bit_depth_reduction").apply(rgb_uint8, severity=1, params={"bits": 9})
    with pytest.raises(InvalidParameterError):
        registry.get("perspective_transform").apply(
            rgb_uint8, severity=1, params={"distortion_scale": 0.9}
        )
    with pytest.raises(InvalidParameterError):
        registry.get("random_occlusion").apply(
            rgb_uint8, severity=1, params={"fill_mode": "checkered"}
        )


@pytest.mark.parametrize(
    "name",
    ["affine_transform", "perspective_transform", "elastic_transform"],
)
def test_spatial_warps_transform_rgba_alpha_identically_to_rgb(name: str) -> None:
    # Construct RGBA image where alpha mirrors the exact geometric pattern of channel 0 (R)
    pattern = np.zeros((64, 64), dtype=np.uint8)
    pattern[16:48, 16:48] = 220
    pattern[24:40, 24:40] = 60

    rgba = np.stack([pattern, pattern, pattern, pattern], axis=-1)
    corr = registry.get(name)

    out_1 = corr.apply(rgba, severity=4, seed=99)
    out_2 = corr.apply(rgba, severity=4, seed=99)

    assert out_1.shape == (64, 64, 4)
    assert out_1.dtype == np.uint8
    np.testing.assert_array_equal(out_1, out_2)
    # Alpha must undergo the exact same geometric warp & interpolation as RGB
    np.testing.assert_array_equal(out_1[:, :, 3], out_1[:, :, 0])
    # Verify warping actually moved pixels rather than leaving alpha unwarped
    assert not np.array_equal(out_1[:, :, 3], pattern)

    # Constant border mode on affine/perspective must fill out-of-bounds alpha with 0 transparency
    if name in ("affine_transform", "perspective_transform"):
        const_out = corr.apply(
            rgba,
            severity=5,
            seed=7,
            params={"border_mode": "constant"},
        )
        np.testing.assert_array_equal(const_out[:, :, 3], const_out[:, :, 0])

    # Float32 RGBA in [0.0, 1.0] preserves dtype and alignment
    rgba_f32 = (rgba.astype(np.float32) / 255.0).copy()
    out_f32 = corr.apply(rgba_f32, severity=3, seed=55)
    assert out_f32.shape == (64, 64, 4)
    assert out_f32.dtype == np.float32
    np.testing.assert_allclose(out_f32[:, :, 3], out_f32[:, :, 0], atol=1e-6)


def test_pipeline_preserves_rgba_alignment_across_mixed_steps() -> None:
    from degradelab import DegradationPipeline

    pattern = np.zeros((64, 64), dtype=np.uint8)
    pattern[16:48, 16:48] = 200
    rgba = np.stack([pattern, pattern, pattern, pattern], axis=-1)

    pipe = DegradationPipeline(
        [("affine_transform", 3), ("low_light", 2), ("elastic_transform", 3)],
        seed=42,
    )
    out = pipe.apply(rgba)
    assert out.shape == (64, 64, 4)
    assert out.dtype == np.uint8
    # Alpha was warped by affine + elastic (same silhouette), while RGB was darkened by low_light
    rgb_nonzero = out[:, :, 0] > 0
    alpha_nonzero = out[:, :, 3] > 0
    assert np.mean(rgb_nonzero == alpha_nonzero) > 0.98
    assert not np.array_equal(out[:, :, 3], pattern)
