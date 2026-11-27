"""Multiplicative speckle noise corruption."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class SpeckleNoise(BaseCorruption):
    """Multiplicative speckle noise ``I + I * N(0, std^2)``."""

    name = "speckle_noise"
    category = "noise"
    description = (
        "Signal-proportional multiplicative speckle noise modeling coherent interference."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True
    reference = (
        "Multiplicative speckle model (Hendrycks & Dietterich 2019 concept; DegradeLab schedule)"
    )

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"std": 0.06},
                calibration_note="Light multiplicative grain (std=0.06).",
                measurable_target="multiplicative std=0.06",
            ),
            2: SeveritySpec(
                level=2,
                params={"std": 0.12},
                calibration_note="Mild speckle interference (std=0.12).",
                measurable_target="multiplicative std=0.12",
            ),
            3: SeveritySpec(
                level=3,
                params={"std": 0.20},
                calibration_note="Moderate speckle grain (std=0.20).",
                measurable_target="multiplicative std=0.20",
            ),
            4: SeveritySpec(
                level=4,
                params={"std": 0.30},
                calibration_note="Strong coherent speckle degradation (std=0.30).",
                measurable_target="multiplicative std=0.30",
            ),
            5: SeveritySpec(
                level=5,
                params={"std": 0.42},
                calibration_note="Severe speckle noise (std=0.42).",
                measurable_target="multiplicative std=0.42",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        std = float(params["std"])
        if not np.isfinite(std) or std < 0.0 or std > 2.0:
            raise InvalidParameterError(f"std must be finite and in [0.0, 2.0], got {std}.")
        return {"std": std}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        std = params["std"]
        if std == 0.0:
            return image
        noise = rng.normal(loc=0.0, scale=std, size=image.shape).astype(np.float32)
        result: np.ndarray = np.clip(image + image * noise, 0.0, 1.0).astype(
            np.float32, copy=False
        )
        return result
