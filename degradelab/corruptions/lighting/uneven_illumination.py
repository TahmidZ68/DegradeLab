"""Spatially uneven illumination and vignetting corruption."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class UnevenIllumination(BaseCorruption):
    """Smooth spatially varying illumination falloff combining gradient and radial shading."""

    name = "uneven_illumination"
    category = "lighting"
    description = (
        "Simulates non-uniform scene lighting via smooth directional and radial attenuation."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"strength": 0.20, "angle": None},
                calibration_note="Subtle illumination falloff (up to 20% attenuation).",
                measurable_target="strength=0.20",
            ),
            2: SeveritySpec(
                level=2,
                params={"strength": 0.35, "angle": None},
                calibration_note="Mild uneven lighting (up to 35% attenuation).",
                measurable_target="strength=0.35",
            ),
            3: SeveritySpec(
                level=3,
                params={"strength": 0.50, "angle": None},
                calibration_note="Moderate directional/radial shading (up to 50% attenuation).",
                measurable_target="strength=0.50",
            ),
            4: SeveritySpec(
                level=4,
                params={"strength": 0.65, "angle": None},
                calibration_note="Strong uneven lighting leaving one region dim.",
                measurable_target="strength=0.65",
            ),
            5: SeveritySpec(
                level=5,
                params={"strength": 0.80, "angle": None},
                calibration_note="Severe illumination imbalance (up to 80% attenuation).",
                measurable_target="strength=0.80",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        strength = float(params["strength"])
        angle = params.get("angle")
        if not np.isfinite(strength) or strength < 0.0 or strength > 0.98:
            raise InvalidParameterError(
                f"strength must be finite and in [0.0, 0.98], got {strength}."
            )
        if angle is not None:
            angle = float(angle)
            if not np.isfinite(angle):
                raise InvalidParameterError(f"angle must be finite, got {angle}.")
        return {"strength": strength, "angle": angle}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        strength = params["strength"]
        if strength == 0.0:
            return image

        height, width = image.shape[:2]
        angle_rad = np.deg2rad(
            float(rng.uniform(0.0, 360.0)) if params["angle"] is None else float(params["angle"])
        )
        cy = float(rng.uniform(0.25, 0.75))
        cx = float(rng.uniform(0.25, 0.75))

        yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

        # Combine directional plane gradient and off-center radial falloff
        proj = (xx - 0.5) * np.float32(np.cos(angle_rad)) + (yy - 0.5) * np.float32(
            np.sin(angle_rad)
        )
        grad = np.clip(0.5 + proj, 0.0, 1.0)
        radial = np.sqrt(((xx - cx) ** 2 + (yy - cy) ** 2) / 0.5)
        radial = np.clip(radial, 0.0, 1.0)

        atten_field = np.clip(0.55 * grad + 0.45 * radial, 0.0, 1.0)
        gain_map = (np.float32(1.0) - np.float32(strength) * atten_field).astype(np.float32)
        if image.ndim == 3:
            gain_map = gain_map[:, :, np.newaxis]

        result: np.ndarray = np.clip(image * gain_map, 0.0, 1.0).astype(np.float32, copy=False)
        return result
