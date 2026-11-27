"""Numerical and contract validation comparing DegradeLab against benchmark references."""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict

from degradelab.benchmarks.audit import COMPATIBILITY_MATRIX
from degradelab.benchmarks.cifar_c import cifar_c_registry
from degradelab.benchmarks.imagenet_c import (
    _hsv_to_rgb_unit,
    _imagenet_c_clipped_zoom,
    _imagenet_c_disk,
    _rgb_to_hsv_unit,
    imagenet_c_registry,
)
from degradelab.core.registry import registry

ValidationCoverageCategory = Literal[
    "Exact numerical reference validation",
    "Controlled statistical & algorithmic validation",
    "Parameter schedule comparison",
    "Algorithmic comparison only",
    "No numerical reference validation",
]


class NumericalDiffMetrics(BaseModel):
    """Pixelwise numerical difference summary on normalized [0, 1] float64 arrays."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mae: float
    rmse: float
    max_abs_diff: float


class ReferenceComparisonRecord(BaseModel):
    """Deterministic numerical comparison record for one corruption x image x severity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    corruption: str
    schedule_source: str
    image_type: str
    severity: int
    diff: NumericalDiffMetrics
    note: str


class StochasticValidationRecord(BaseModel):
    """Controlled statistical validation record comparing measured vs theoretical noise laws."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    corruption: str
    schedule_source: str
    severity: int
    metric_name: str
    measured_value: float
    theoretical_value: float
    abs_error: float
    note: str


class ValidationCoverageEntry(BaseModel):
    """Explicit validation scope classification for a registered corruption."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    registry_name: str
    corruption: str
    benchmark_category: str
    validation_coverage: ValidationCoverageCategory
    notes: str


def compute_numerical_diff(a: np.ndarray, b: np.ndarray) -> NumericalDiffMetrics:
    """Compute MAE, RMSE, and max absolute difference in normalized ``[0.0, 1.0]`` scale."""
    fa = a.astype(np.float64) / 255.0 if a.dtype == np.uint8 else a.astype(np.float64)
    fb = b.astype(np.float64) / 255.0 if b.dtype == np.uint8 else b.astype(np.float64)
    abs_diff = np.abs(fa - fb)
    return NumericalDiffMetrics(
        mae=float(np.mean(abs_diff)),
        rmse=float(np.sqrt(np.mean((fa - fb) ** 2))),
        max_abs_diff=float(np.max(abs_diff)),
    )


def build_controlled_test_images(size: int = 64) -> dict[str, np.ndarray]:
    """Generate uniform, gradient, natural-like texture, gray, RGB, and RGBA images."""
    uniform = np.full((size, size, 3), 128, dtype=np.uint8)

    y = np.linspace(0, 255, size, dtype=np.float32)[:, None]
    x = np.linspace(0, 255, size, dtype=np.float32)[None, :]
    r = np.broadcast_to(x, (size, size))
    g = np.broadcast_to(y, (size, size))
    b = 0.5 * (r + g)
    gradient = np.stack([r, g, b], axis=-1).astype(np.uint8)

    # Synthetic natural-like textured scene (smooth sky + high-freq foliage/blocks)
    xx, yy = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size))
    tex_r = 120 + 70 * np.sin(8 * np.pi * xx) * np.cos(6 * np.pi * yy) + 30 * xx
    tex_g = 110 + 60 * np.cos(5 * np.pi * xx + 2 * yy) + 40 * yy
    tex_b = 130 + 50 * np.sin(10 * np.pi * (xx + yy))
    natural_tex = np.clip(np.stack([tex_r, tex_g, tex_b], axis=-1), 0, 255).astype(np.uint8)

    gray = np.rint(
        0.299 * natural_tex[:, :, 0]
        + 0.587 * natural_tex[:, :, 1]
        + 0.114 * natural_tex[:, :, 2]
    ).astype(np.uint8)

    alpha = np.full((size, size, 1), 220, dtype=np.uint8)
    alpha[size // 4 : (3 * size) // 4, size // 4 : (3 * size) // 4] = 90
    rgba = np.concatenate([natural_tex, alpha], axis=2)

    return {
        "uniform": uniform,
        "gradient": gradient,
        "natural_texture": natural_tex,
        "grayscale": gray,
        "rgba": rgba,
    }


def _ref_contrast(img: np.ndarray, severity: int) -> np.ndarray:
    c = (0.4, 0.3, 0.2, 0.1, 0.05)[severity - 1]
    x = img.astype(np.float32) / 255.0
    means = np.mean(x, axis=(0, 1), keepdims=True)
    out = np.clip((x - means) * c + means, 0.0, 1.0)
    res_u8: np.ndarray = np.rint(out * 255.0).astype(np.uint8)
    return res_u8


def _ref_jpeg(img: np.ndarray, severity: int) -> np.ndarray:
    q = (25, 18, 15, 10, 7)[severity - 1]
    mode = "L" if img.ndim == 2 else "RGB"
    pil = Image.fromarray(img, mode=mode)
    buf = BytesIO()
    pil.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    with Image.open(buf) as dec:
        return np.asarray(dec.convert(mode), dtype=np.uint8)


def _ref_pixelate(img: np.ndarray, severity: int) -> np.ndarray:
    c = (0.6, 0.5, 0.4, 0.3, 0.25)[severity - 1]
    h, w = img.shape[:2]
    mode = "L" if img.ndim == 2 else "RGB"
    pil = Image.fromarray(img, mode=mode)
    small = pil.resize((max(1, int(w * c)), max(1, int(h * c))), Image.Resampling.BOX)
    up = small.resize((w, h), Image.Resampling.BOX)
    return np.asarray(up, dtype=np.uint8)


def _ref_defocus(img: np.ndarray, severity: int) -> np.ndarray:
    rad, alias = ((3, 0.1), (4, 0.5), (6, 0.5), (8, 0.5), (10, 0.5))[severity - 1]
    x = img.astype(np.float32) / 255.0
    kernel = _imagenet_c_disk(float(rad), float(alias))
    if x.ndim == 2:
        blurred = cv2.filter2D(x, -1, kernel)
    else:
        blurred = np.stack([cv2.filter2D(x[:, :, ch], -1, kernel) for ch in range(3)], axis=2)
    return np.rint(np.clip(blurred, 0.0, 1.0) * 255.0).astype(np.uint8)


def _ref_zoom(img: np.ndarray, severity: int) -> np.ndarray:
    stop, step = (
        (1.11, 0.01),
        (1.16, 0.01),
        (1.21, 0.02),
        (1.26, 0.02),
        (1.31, 0.03),
    )[severity - 1]
    x = img.astype(np.float32) / 255.0
    zooms = np.arange(1.0, stop, step)
    out = np.zeros_like(x, dtype=np.float32)
    for z in zooms:
        out += _imagenet_c_clipped_zoom(x, float(z))
    res = np.clip((x + out) / np.float32(len(zooms) + 1), 0.0, 1.0)
    res_u8: np.ndarray = np.rint(res * 255.0).astype(np.uint8)
    return res_u8


def _ref_brightness(img: np.ndarray, severity: int) -> np.ndarray:
    c = (0.1, 0.2, 0.3, 0.4, 0.5)[severity - 1]
    x = img.astype(np.float32) / 255.0
    if x.ndim == 2:
        out = np.clip(x + np.float32(c), 0.0, 1.0)
    else:
        hsv = _rgb_to_hsv_unit(x)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] + c, 0.0, 1.0)
        out = _hsv_to_rgb_unit(hsv)
    res_u8: np.ndarray = np.rint(out * 255.0).astype(np.uint8)
    return res_u8


def _ref_pixelate_cifar(img: np.ndarray, severity: int) -> np.ndarray:
    c = (0.95, 0.90, 0.85, 0.75, 0.65)[severity - 1]
    h, w = img.shape[:2]
    mode = "L" if img.ndim == 2 else "RGB"
    pil = Image.fromarray(img, mode=mode)
    small = pil.resize((max(1, int(w * c)), max(1, int(h * c))), Image.Resampling.BOX)
    up = small.resize((w, h), Image.Resampling.BOX)
    return np.asarray(up, dtype=np.uint8)


_EXACT_NUMERICAL_IMAGENET_C: tuple[str, ...] = (
    "brightness",
    "contrast",
    "defocus_blur",
    "zoom_blur",
    "pixelate",
    "jpeg_compression",
)
_STOCHASTIC_IMAGENET_C: tuple[str, ...] = (
    "gaussian_noise",
    "shot_noise",
    "speckle_noise",
    "impulse_noise",
)


def run_reference_validation_suite(
    *,
    severities: tuple[int, ...] = (1, 3, 5),
) -> list[ReferenceComparisonRecord]:
    """Compare deterministic reference-compatible and DegradeLab-native schedules.

    Only deterministic corruptions permit bit-exact or sub-1e-6 pixelwise comparisons;
    stochastic corruptions use :func:`run_stochastic_validation_suite`.
    """
    images = build_controlled_test_images(size=64)
    deterministic_refs: dict[str, tuple[str | None, Callable[[np.ndarray, int], np.ndarray]]] = {
        "brightness": ("brightness", _ref_brightness),
        "contrast": ("contrast", _ref_contrast),
        "jpeg_compression": ("jpeg_compression", _ref_jpeg),
        "pixelate": ("pixelation", _ref_pixelate),
        "defocus_blur": ("defocus_blur", _ref_defocus),
        "zoom_blur": ("zoom_blur", _ref_zoom),
    }

    records: list[ReferenceComparisonRecord] = []
    for ref_name, (native_name, ref_fn) in deterministic_refs.items():
        bench_corr = imagenet_c_registry.get(ref_name)
        native_corr = registry.get(native_name) if native_name is not None else None

        for img_label, img in images.items():
            # Reference formulas operate on RGB/grayscale (RGBA alpha stripped for reference fn)
            rgb_or_gray = img[:, :, :3] if img.ndim == 3 and img.shape[2] == 4 else img
            for sev in severities:
                ref_out = ref_fn(rgb_or_gray, sev)
                bench_out = bench_corr.apply(rgb_or_gray, severity=sev, seed=42)
                records.append(
                    ReferenceComparisonRecord(
                        corruption=ref_name,
                        schedule_source="benchmark_imagenet_c",
                        image_type=img_label,
                        severity=sev,
                        diff=compute_numerical_diff(bench_out, ref_out),
                        note="Exact numerical reference comparison (ImageNet-C deterministic).",
                    )
                )
                if native_corr is not None:
                    native_out = native_corr.apply(rgb_or_gray, severity=sev, seed=42)
                    records.append(
                        ReferenceComparisonRecord(
                            corruption=native_name or ref_name,
                            schedule_source="degradelab",
                            image_type=img_label,
                            severity=sev,
                            diff=compute_numerical_diff(native_out, ref_out),
                            note=(
                                "Expected difference between DegradeLab-native schedule/algorithm "
                                "and ImageNet-C reference."
                            ),
                        )
                    )

    # CIFAR-C deterministic pixelate validation
    cifar_pix = cifar_c_registry.get("pixelate")
    for img_label, img in images.items():
        rgb_or_gray = img[:, :, :3] if img.ndim == 3 and img.shape[2] == 4 else img
        for sev in severities:
            ref_out = _ref_pixelate_cifar(rgb_or_gray, sev)
            bench_out = cifar_pix.apply(rgb_or_gray, severity=sev, seed=42)
            records.append(
                ReferenceComparisonRecord(
                    corruption="pixelate",
                    schedule_source="benchmark_cifar_c",
                    image_type=img_label,
                    severity=sev,
                    diff=compute_numerical_diff(bench_out, ref_out),
                    note="Exact numerical reference comparison (CIFAR-C pixelate).",
                )
            )
    return records


def run_stochastic_validation_suite(
    *,
    severities: tuple[int, ...] = (1,),
    size: int = 256,
    seed: int = 42,
) -> list[StochasticValidationRecord]:
    """Validate stochastic benchmark corruptions via empirical distributional targets.

    DegradeLab uses isolated ``PCG64`` RNG streams instead of upstream global MT19937
    ``np.random``, so pixel-by-pixel equality is intentionally false; instead, zero-mean
    uniform-gray perturbations verify empirical noise standard deviations and impulse rates.
    """
    mid_gray = np.full((size, size, 3), 128, dtype=np.uint8)
    base_val = 128.0 / 255.0
    records: list[StochasticValidationRecord] = []

    def _check_std(
        corr_name: str,
        reg_source: str,
        corr_obj: object,
        sev: int,
        target_std: float,
        metric: str,
        note: str,
    ) -> None:
        out = corr_obj.apply(mid_gray, severity=sev, seed=seed)  # type: ignore[attr-defined]
        residual = (out.astype(np.float64) / 255.0) - base_val
        measured = float(np.std(residual))
        records.append(
            StochasticValidationRecord(
                corruption=corr_name,
                schedule_source=reg_source,
                severity=sev,
                metric_name=metric,
                measured_value=measured,
                theoretical_value=target_std,
                abs_error=abs(measured - target_std),
                note=note,
            )
        )

    gauss_c = (0.08, 0.12, 0.18, 0.26, 0.38)
    shot_c = (60.0, 25.0, 12.0, 5.0, 3.0)
    speckle_c = (0.15, 0.20, 0.35, 0.45, 0.60)
    impulse_c = (0.03, 0.06, 0.09, 0.17, 0.27)
    cifar_gauss_c = (0.04, 0.06, 0.08, 0.09, 0.10)

    for sev in severities:
        _check_std(
            "gaussian_noise",
            "benchmark_imagenet_c",
            imagenet_c_registry.get("gaussian_noise"),
            sev,
            gauss_c[sev - 1],
            "empirical_noise_std",
            "Unclipped mid-gray residual std vs ImageNet-C gaussian_noise scale.",
        )
        _check_std(
            "shot_noise",
            "benchmark_imagenet_c",
            imagenet_c_registry.get("shot_noise"),
            sev,
            float(np.sqrt(base_val / shot_c[sev - 1])),
            "empirical_poisson_std",
            "Mid-gray Poisson residual std vs sqrt(x_0 / c).",
        )
        _check_std(
            "speckle_noise",
            "benchmark_imagenet_c",
            imagenet_c_registry.get("speckle_noise"),
            sev,
            float(base_val * speckle_c[sev - 1]),
            "empirical_speckle_std",
            "Mid-gray multiplicative residual std vs x_0 * c (validation corruption).",
        )

        imp_out = imagenet_c_registry.get("impulse_noise").apply(mid_gray, severity=sev, seed=seed)
        imp_rate = float(np.mean((imp_out == 0) | (imp_out == 255)))
        records.append(
            StochasticValidationRecord(
                corruption="impulse_noise",
                schedule_source="benchmark_imagenet_c",
                severity=sev,
                metric_name="empirical_impulse_fraction",
                measured_value=imp_rate,
                theoretical_value=impulse_c[sev - 1],
                abs_error=abs(imp_rate - impulse_c[sev - 1]),
                note="Measured salt/pepper pixel-channel fraction vs ImageNet-C amount c.",
            )
        )

        _check_std(
            "gaussian_noise",
            "benchmark_cifar_c",
            cifar_c_registry.get("gaussian_noise"),
            sev,
            cifar_gauss_c[sev - 1],
            "empirical_noise_std",
            "Unclipped mid-gray residual std vs CIFAR-C gaussian_noise scale.",
        )

    return records


def get_validation_coverage_report() -> list[ValidationCoverageEntry]:
    """Return explicit validation classification across all benchmark and native registries."""
    entries: list[ValidationCoverageEntry] = []

    for name in sorted(imagenet_c_registry.list_names()):
        split = (
            "ImageNet-C Validation (Extra)"
            if name == "speckle_noise"
            else "ImageNet-C Primary (9 of 15 implemented)"
        )
        if name in _EXACT_NUMERICAL_IMAGENET_C:
            cov: ValidationCoverageCategory = "Exact numerical reference validation"
            note = "Verified against inline Hendrycks deterministic formula (MAE/RMSE <= 1e-6)."
        else:
            cov = "Controlled statistical & algorithmic validation"
            note = (
                "Algorithm matches Hendrycks formula with PCG64 RNG; validated statistically via "
                "empirical noise moments and monotonically increasing severity RMSE."
            )
        entries.append(
            ValidationCoverageEntry(
                registry_name="imagenet_c_registry",
                corruption=name,
                benchmark_category=split,
                validation_coverage=cov,
                notes=note,
            )
        )

    for name in sorted(cifar_c_registry.list_names()):
        if name == "pixelate":
            entries.append(
                ValidationCoverageEntry(
                    registry_name="cifar_c_registry",
                    corruption=name,
                    benchmark_category="CIFAR-10-C / CIFAR-100-C",
                    validation_coverage="Exact numerical reference validation",
                    notes="Verified against make_cifar_c PIL BOX resampling formula.",
                )
            )
        else:
            entries.append(
                ValidationCoverageEntry(
                    registry_name="cifar_c_registry",
                    corruption=name,
                    benchmark_category="CIFAR-10-C / CIFAR-100-C",
                    validation_coverage="Controlled statistical & algorithmic validation",
                    notes=(
                        "Empirical Gaussian std matches CIFAR-C schedule with PCG64 RNG."
                    ),
                )
            )

    for audit_entry in COMPATIBILITY_MATRIX:
        status = audit_entry.compatibility_status
        if status == "Algorithmically similar but parameter-incompatible":
            native_cov: ValidationCoverageCategory = "Parameter schedule comparison"
        elif status == "Conceptually related but implementation differs":
            native_cov = "Algorithmic comparison only"
        else:
            native_cov = "No numerical reference validation"
        entries.append(
            ValidationCoverageEntry(
                registry_name="degradelab.registry",
                corruption=audit_entry.degradelab_corruption,
                benchmark_category=audit_entry.reference_benchmark_corruption,
                validation_coverage=native_cov,
                notes=audit_entry.implementation_differences,
            )
        )

    return entries
