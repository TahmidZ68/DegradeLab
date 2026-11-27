"""Synthetic falling snow weather degradation."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption
from degradelab.corruptions.blur.motion import _build_motion_kernel


@register_corruption
class Snow(BaseCorruption):
    """Synthetic falling snow combining multi-scale blurred snowflakes and bright winter veil."""

    name = "snow"
    category = "weather"
    description = (
        "Controlled synthetic approximation of falling snow particles and winter atmospheric veil."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True
    reference = "Snow particle synthesis (Hendrycks & Dietterich 2019 concept; DegradeLab schedule)"

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"flake_density": 0.004, "streak_length": 7, "veil": 0.06},
                calibration_note="Light flurries with sparse snowflakes.",
                measurable_target="flake_density=0.004, veil=0.06",
            ),
            2: SeveritySpec(
                level=2,
                params={"flake_density": 0.008, "streak_length": 9, "veil": 0.12},
                calibration_note="Mild snowfall with light atmospheric whitening.",
                measurable_target="flake_density=0.008, veil=0.12",
            ),
            3: SeveritySpec(
                level=3,
                params={"flake_density": 0.015, "streak_length": 13, "veil": 0.18},
                calibration_note="Moderate snowfall partially occluding scene detail.",
                measurable_target="flake_density=0.015, veil=0.18",
            ),
            4: SeveritySpec(
                level=4,
                params={"flake_density": 0.025, "streak_length": 17, "veil": 0.26},
                calibration_note="Heavy snow with dense blurred flakes and haze.",
                measurable_target="flake_density=0.025, veil=0.26",
            ),
            5: SeveritySpec(
                level=5,
                params={"flake_density": 0.040, "streak_length": 21, "veil": 0.36},
                calibration_note="Blizzard-like synthetic snow strongly obscuring textures.",
                measurable_target="flake_density=0.040, veil=0.36",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        density = float(params["flake_density"])
        streak = params["streak_length"]
        veil = float(params.get("veil", 0.15))
        if not np.isfinite(density) or density < 0.0 or density > 0.25:
            raise InvalidParameterError(
                f"flake_density must be finite and in [0.0, 0.25], got {density}."
            )
        if isinstance(streak, bool) or not isinstance(streak, int):
            raise InvalidParameterError("streak_length must be an odd integer.")
        if streak < 3 or streak > 75 or streak % 2 == 0:
            raise InvalidParameterError(
                f"streak_length must be an odd integer in [3, 75], got {streak}."
            )
        if not np.isfinite(veil) or veil < 0.0 or veil > 0.8:
            raise InvalidParameterError(f"veil must be finite and in [0.0, 0.8], got {veil}.")
        return {"flake_density": density, "streak_length": streak, "veil": veil}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        height, width = image.shape[:2]
        veil = np.float32(params["veil"])
        snowy = image * (np.float32(1.0) - veil) + np.float32(0.92) * veil

        density = params["flake_density"]
        if density == 0.0:
            early: np.ndarray = np.clip(snowy, 0.0, 1.0).astype(np.float32, copy=False)
            return early

        angle = float(rng.uniform(-25.0, 25.0))
        # Combine foreground crisp flakes and softer background flakes
        seeds = (rng.random((height, width)) < density).astype(np.float32)
        weights = rng.uniform(0.5, 1.0, size=(height, width)).astype(np.float32)
        particles = seeds * weights

        kernel = _build_motion_kernel(params["streak_length"], 90.0 + angle)
        streaks = cv2.filter2D(particles, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        soft_flakes = cv2.GaussianBlur(
            particles,
            ksize=(0, 0),
            sigmaX=1.2,
            sigmaY=1.2,
            borderType=cv2.BORDER_CONSTANT,
        )
        snow_layer = streaks * np.float32(0.7) + soft_flakes * np.float32(0.9)
        max_val = float(np.max(snow_layer))
        if max_val > 1e-6:
            snow_layer = snow_layer / np.float32(max_val)

        if image.ndim == 3:
            snow_layer = snow_layer[:, :, np.newaxis]

        combined = snowy + snow_layer * (np.float32(1.0) - snowy)
        result: np.ndarray = np.clip(combined, 0.0, 1.0).astype(np.float32, copy=False)
        return result
