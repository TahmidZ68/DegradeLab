"""Disk-kernel optical defocus blur corruption."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


def _build_disk_kernel(radius: float, alias_sigma: float) -> np.ndarray:
    """Create a normalized circular pillbox PSF kernel smoothed by ``alias_sigma``."""
    kernel_width = max(5, round(radius) * 2 + 5)
    if kernel_width % 2 == 0:
        kernel_width += 1
    center = kernel_width // 2
    yy, xx = np.ogrid[:kernel_width, :kernel_width]
    dist = np.sqrt((xx - center) ** 2 + (yy - center) ** 2)
    kernel = (dist <= radius).astype(np.float32)
    if alias_sigma > 0.0:
        kernel = cv2.GaussianBlur(
            kernel,
            ksize=(0, 0),
            sigmaX=alias_sigma,
            sigmaY=alias_sigma,
            borderType=cv2.BORDER_CONSTANT,
        )
    total = float(np.sum(kernel))
    if total <= 0.0:
        kernel[center, center] = 1.0
        total = 1.0
    normalized: np.ndarray = (kernel / np.float32(total)).astype(np.float32)
    return normalized


@register_corruption
class DefocusBlur(BaseCorruption):
    """Out-of-focus optical blur using an anti-aliased circular disk PSF."""

    name = "defocus_blur"
    category = "blur"
    description = (
        "Out-of-focus blur modeled via a circular aperture disk point-spread function."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True
    reference = "Disk PSF defocus blur (Hendrycks & Dietterich 2019 concept; DegradeLab schedule)"

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"radius": 1.5, "alias_sigma": 0.4},
                calibration_note="Slight optical misfocus (disk radius=1.5 px).",
                measurable_target="radius=1.5 px",
            ),
            2: SeveritySpec(
                level=2,
                params={"radius": 2.5, "alias_sigma": 0.5},
                calibration_note="Mild defocus softening edges (disk radius=2.5 px).",
                measurable_target="radius=2.5 px",
            ),
            3: SeveritySpec(
                level=3,
                params={"radius": 4.0, "alias_sigma": 0.6},
                calibration_note="Moderate out-of-focus blur (disk radius=4.0 px).",
                measurable_target="radius=4.0 px",
            ),
            4: SeveritySpec(
                level=4,
                params={"radius": 6.0, "alias_sigma": 0.8},
                calibration_note="Strong defocus blur (disk radius=6.0 px).",
                measurable_target="radius=6.0 px",
            ),
            5: SeveritySpec(
                level=5,
                params={"radius": 8.5, "alias_sigma": 1.0},
                calibration_note="Severe defocus blur (disk radius=8.5 px).",
                measurable_target="radius=8.5 px",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        radius = float(params["radius"])
        alias_sigma = float(params.get("alias_sigma", 0.5))
        if not np.isfinite(radius) or radius < 0.0 or radius > 40.0:
            raise InvalidParameterError(f"radius must be finite and in [0.0, 40.0], got {radius}.")
        if not np.isfinite(alias_sigma) or alias_sigma < 0.0 or alias_sigma > 5.0:
            raise InvalidParameterError(
                f"alias_sigma must be finite and in [0.0, 5.0], got {alias_sigma}."
            )
        return {"radius": radius, "alias_sigma": alias_sigma}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng  # Deterministic PSF convolution
        if params["radius"] == 0.0:
            return image
        kernel = _build_disk_kernel(params["radius"], params["alias_sigma"])
        blurred = cv2.filter2D(
            image,
            ddepth=-1,
            kernel=kernel,
            borderType=cv2.BORDER_REFLECT_101,
        )
        result: np.ndarray = np.clip(blurred.astype(np.float32), 0.0, 1.0).astype(
            np.float32, copy=False
        )
        return result
