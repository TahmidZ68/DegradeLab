"""Soft-feathered cast shadow simulation corruption."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class ShadowSimulation(BaseCorruption):
    """Simulated cast shadow across part of the image with soft penumbra edges."""

    name = "shadow_simulation"
    category = "lighting"
    description = "Simulates a soft-edged cast shadow darkening a randomized region."
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"opacity": 0.25, "softness": 0.06, "coverage": 0.35},
                calibration_note="Faint shadow darkening ~35% area by 25%.",
                measurable_target="opacity=0.25, coverage=0.35",
            ),
            2: SeveritySpec(
                level=2,
                params={"opacity": 0.40, "softness": 0.05, "coverage": 0.42},
                calibration_note="Mild cast shadow (40% attenuation).",
                measurable_target="opacity=0.40, coverage=0.42",
            ),
            3: SeveritySpec(
                level=3,
                params={"opacity": 0.55, "softness": 0.04, "coverage": 0.50},
                calibration_note="Moderate cast shadow across half the frame.",
                measurable_target="opacity=0.55, coverage=0.50",
            ),
            4: SeveritySpec(
                level=4,
                params={"opacity": 0.68, "softness": 0.035, "coverage": 0.58},
                calibration_note="Strong sharp-edged shadow (68% attenuation).",
                measurable_target="opacity=0.68, coverage=0.58",
            ),
            5: SeveritySpec(
                level=5,
                params={"opacity": 0.80, "softness": 0.025, "coverage": 0.65},
                calibration_note="Deep shadow heavily darkening most of the scene.",
                measurable_target="opacity=0.80, coverage=0.65",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        opacity = float(params["opacity"])
        softness = float(params.get("softness", 0.04))
        coverage = float(params.get("coverage", 0.5))
        if not np.isfinite(opacity) or opacity < 0.0 or opacity > 0.95:
            raise InvalidParameterError(f"opacity must be in [0.0, 0.95], got {opacity}.")
        if not np.isfinite(softness) or softness < 0.0 or softness > 0.3:
            raise InvalidParameterError(f"softness must be in [0.0, 0.3], got {softness}.")
        if not np.isfinite(coverage) or coverage <= 0.0 or coverage >= 1.0:
            raise InvalidParameterError(f"coverage must be in (0.0, 1.0), got {coverage}.")
        return {"opacity": opacity, "softness": softness, "coverage": coverage}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        opacity = params["opacity"]
        if opacity == 0.0:
            return image

        height, width = image.shape[:2]
        angle_rad = float(rng.uniform(0.0, 2.0 * np.pi))
        yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]

        signed_dist = xx * np.float32(np.cos(angle_rad)) + yy * np.float32(np.sin(angle_rad))
        threshold = np.float32(1.0 - 2.0 * params["coverage"])
        mask = (signed_dist <= threshold).astype(np.float32)

        sigma = max(0.5, float(min(height, width)) * params["softness"])
        soft_mask = cv2.GaussianBlur(
            mask,
            ksize=(0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REPLICATE,
        ).astype(np.float32)

        multiplier = np.float32(1.0) - np.float32(opacity) * soft_mask
        if image.ndim == 3:
            multiplier = multiplier[:, :, np.newaxis]

        result: np.ndarray = np.clip(image * multiplier, 0.0, 1.0).astype(np.float32, copy=False)
        return result
