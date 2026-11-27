"""Synthetic rain streak and atmospheric haze degradation."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption
from degradelab.corruptions.blur.motion import _build_motion_kernel


@register_corruption
class Rain(BaseCorruption):
    """Synthetic falling rain streaks combined with mild atmospheric scattering."""

    name = "rain"
    category = "weather"
    description = (
        "Controlled approximation of falling rain streaks and light atmospheric haze."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={
                    "drop_density": 0.004,
                    "streak_length": 11,
                    "streak_intensity": 0.45,
                    "angle": -12.0,
                    "haze_factor": 0.05,
                },
                calibration_note="Light drizzle with sparse thin rain streaks.",
                measurable_target="drop_density=0.004, streak_length=11 px",
            ),
            2: SeveritySpec(
                level=2,
                params={
                    "drop_density": 0.009,
                    "streak_length": 15,
                    "streak_intensity": 0.55,
                    "angle": -14.0,
                    "haze_factor": 0.10,
                },
                calibration_note="Mild rainfall with visible streaks and light haze.",
                measurable_target="drop_density=0.009, streak_length=15 px",
            ),
            3: SeveritySpec(
                level=3,
                params={
                    "drop_density": 0.016,
                    "streak_length": 21,
                    "streak_intensity": 0.65,
                    "angle": -16.0,
                    "haze_factor": 0.16,
                },
                calibration_note="Moderate rain reducing local contrast and edge clarity.",
                measurable_target="drop_density=0.016, streak_length=21 px",
            ),
            4: SeveritySpec(
                level=4,
                params={
                    "drop_density": 0.025,
                    "streak_length": 27,
                    "streak_intensity": 0.75,
                    "angle": -18.0,
                    "haze_factor": 0.24,
                },
                calibration_note="Heavy rain with dense streaks and atmospheric veiling.",
                measurable_target="drop_density=0.025, streak_length=27 px",
            ),
            5: SeveritySpec(
                level=5,
                params={
                    "drop_density": 0.038,
                    "streak_length": 35,
                    "streak_intensity": 0.85,
                    "angle": -20.0,
                    "haze_factor": 0.34,
                },
                calibration_note="Torrential rain heavily occluding textures and contrast.",
                measurable_target="drop_density=0.038, streak_length=35 px",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        drop_density = float(params["drop_density"])
        streak_length = params["streak_length"]
        streak_intensity = float(params["streak_intensity"])
        angle = float(params.get("angle", -15.0))
        haze_factor = float(params.get("haze_factor", 0.15))

        if not np.isfinite(drop_density) or drop_density < 0.0 or drop_density > 0.25:
            raise InvalidParameterError(
                f"drop_density must be finite and in [0.0, 0.25], got {drop_density}."
            )
        if isinstance(streak_length, bool) or not isinstance(streak_length, int):
            raise InvalidParameterError("streak_length must be an odd integer.")
        if streak_length < 3 or streak_length > 101 or streak_length % 2 == 0:
            raise InvalidParameterError(
                f"streak_length must be an odd integer in [3, 101], got {streak_length}."
            )
        if not np.isfinite(streak_intensity) or streak_intensity < 0.0 or streak_intensity > 1.0:
            raise InvalidParameterError(
                f"streak_intensity must be finite and in [0.0, 1.0], got {streak_intensity}."
            )
        if not np.isfinite(angle) or angle < -90.0 or angle > 90.0:
            raise InvalidParameterError(f"angle must be in [-90.0, 90.0], got {angle}.")
        if not np.isfinite(haze_factor) or haze_factor < 0.0 or haze_factor > 0.8:
            raise InvalidParameterError(
                f"haze_factor must be finite and in [0.0, 0.8], got {haze_factor}."
            )
        return {
            "drop_density": drop_density,
            "streak_length": streak_length,
            "streak_intensity": streak_intensity,
            "angle": angle,
            "haze_factor": haze_factor,
        }

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        height, width = image.shape[:2]
        density = params["drop_density"]
        haze = np.float32(params["haze_factor"])

        # Apply subtle atmospheric veiling haze
        rainy = image * (np.float32(1.0) - haze) + np.float32(0.75) * haze
        if density == 0.0:
            early_out: np.ndarray = np.clip(rainy, 0.0, 1.0).astype(np.float32, copy=False)
            return early_out

        # Generate sparse droplet impulses and smear along streak angle (0 deg = horizontal,
        # so 90 + angle aligns streaks near vertical).
        impulses = (rng.random((height, width)) < density).astype(np.float32)
        intensities = rng.uniform(0.5, 1.0, size=(height, width)).astype(np.float32)
        droplets = impulses * intensities

        kernel = _build_motion_kernel(params["streak_length"], 90.0 + params["angle"])
        streaks = cv2.filter2D(
            droplets,
            ddepth=-1,
            kernel=kernel,
            borderType=cv2.BORDER_CONSTANT,
        )
        max_streak = float(np.max(streaks))
        if max_streak > 1e-6:
            streaks = (streaks / np.float32(max_streak)) * np.float32(params["streak_intensity"])

        if image.ndim == 3:
            streaks = streaks[:, :, np.newaxis]

        # Screen-like additive blend bounded to [0, 1]
        combined = rainy + streaks * (np.float32(1.0) - rainy)
        result: np.ndarray = np.clip(combined, 0.0, 1.0).astype(np.float32, copy=False)
        return result
