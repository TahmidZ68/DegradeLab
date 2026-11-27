"""Power-law gamma tone-curve distortion."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class GammaDistortion(BaseCorruption):
    """Non-linear power-law tone curve distortion ``I ** gamma``."""

    name = "gamma_distortion"
    category = "lighting"
    description = "Applies non-linear gamma tone-curve distortion to pixel intensities."
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"gamma": 1.25},
                calibration_note="Slight midtone darkening (gamma=1.25).",
                measurable_target="gamma=1.25",
            ),
            2: SeveritySpec(
                level=2,
                params={"gamma": 1.55},
                calibration_note="Mild gamma distortion (gamma=1.55).",
                measurable_target="gamma=1.55",
            ),
            3: SeveritySpec(
                level=3,
                params={"gamma": 1.90},
                calibration_note="Moderate gamma compression of shadows (gamma=1.90).",
                measurable_target="gamma=1.90",
            ),
            4: SeveritySpec(
                level=4,
                params={"gamma": 2.35},
                calibration_note="Strong gamma distortion (gamma=2.35).",
                measurable_target="gamma=2.35",
            ),
            5: SeveritySpec(
                level=5,
                params={"gamma": 2.90},
                calibration_note="Severe non-linear shadow crushing (gamma=2.90).",
                measurable_target="gamma=2.90",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        gamma = float(params["gamma"])
        if not np.isfinite(gamma) or gamma <= 0.05 or gamma > 10.0:
            raise InvalidParameterError(
                f"gamma must be finite and in (0.05, 10.0], got {gamma}."
            )
        return {"gamma": gamma}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng  # Deterministic tone curve
        powered = np.power(
            np.clip(image, 0.0, 1.0),
            params["gamma"],
            dtype=np.float32,
        )
        result: np.ndarray = np.clip(powered, 0.0, 1.0).astype(np.float32, copy=False)
        return result
