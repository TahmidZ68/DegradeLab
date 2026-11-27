"""Low-light illumination degradation."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class LowLight(BaseCorruption):
    """Simulated low-light underexposure via exposure scaling and gamma compression."""

    name = "low_light"
    category = "lighting"
    description = (
        "Simulates underexposed low-light scenes via exposure scaling and non-linear gamma."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"exposure_factor": 0.75, "gamma": 1.10},
                calibration_note="Mild dimness (~25-30% luminance reduction).",
                measurable_target="exposure_factor=0.75, gamma=1.10",
            ),
            2: SeveritySpec(
                level=2,
                params={"exposure_factor": 0.55, "gamma": 1.25},
                calibration_note="Dim indoor lighting (~45-55% luminance reduction).",
                measurable_target="exposure_factor=0.55, gamma=1.25",
            ),
            3: SeveritySpec(
                level=3,
                params={"exposure_factor": 0.38, "gamma": 1.45},
                calibration_note="Low-light dusk conditions (~65-72% luminance reduction).",
                measurable_target="exposure_factor=0.38, gamma=1.45",
            ),
            4: SeveritySpec(
                level=4,
                params={"exposure_factor": 0.24, "gamma": 1.70},
                calibration_note="Poorly lit night scene (~80-85% luminance reduction).",
                measurable_target="exposure_factor=0.24, gamma=1.70",
            ),
            5: SeveritySpec(
                level=5,
                params={"exposure_factor": 0.14, "gamma": 2.00},
                calibration_note="Severe darkness (>88% luminance reduction in midtones).",
                measurable_target="exposure_factor=0.14, gamma=2.00",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        exposure = float(params["exposure_factor"])
        gamma = float(params["gamma"])
        if not np.isfinite(exposure) or exposure <= 0.0 or exposure > 1.0:
            raise InvalidParameterError(
                f"exposure_factor must be finite and in (0.0, 1.0], got {exposure}."
            )
        if not np.isfinite(gamma) or gamma < 1.0 or gamma > 5.0:
            raise InvalidParameterError(
                f"gamma must be finite and in [1.0, 5.0], got {gamma}."
            )
        return {"exposure_factor": exposure, "gamma": gamma}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng  # Deterministic photometric curve
        darkened = np.power(np.clip(image, 0.0, 1.0), params["gamma"], dtype=np.float32)
        scaled = darkened * np.float32(params["exposure_factor"])
        result: np.ndarray = np.clip(scaled, 0.0, 1.0).astype(np.float32, copy=False)
        return result
