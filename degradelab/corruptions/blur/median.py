"""Non-linear spatial median blur corruption."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import median_filter

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class MedianBlur(BaseCorruption):
    """Spatial median filtering attenuating fine texture while preserving step edges."""

    name = "median_blur"
    category = "blur"
    description = "2D spatial median filter smoothing fine textures and high-frequency detail."
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"kernel_size": 3},
                calibration_note="Light 3x3 median smoothing.",
                measurable_target="kernel_size=3",
            ),
            2: SeveritySpec(
                level=2,
                params={"kernel_size": 5},
                calibration_note="Mild 5x5 median smoothing.",
                measurable_target="kernel_size=5",
            ),
            3: SeveritySpec(
                level=3,
                params={"kernel_size": 7},
                calibration_note="Moderate 7x7 median smoothing flattening textures.",
                measurable_target="kernel_size=7",
            ),
            4: SeveritySpec(
                level=4,
                params={"kernel_size": 9},
                calibration_note="Strong 9x9 median smoothing.",
                measurable_target="kernel_size=9",
            ),
            5: SeveritySpec(
                level=5,
                params={"kernel_size": 13},
                calibration_note="Heavy 13x13 median smoothing producing painterly regions.",
                measurable_target="kernel_size=13",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        k = params["kernel_size"]
        if isinstance(k, bool) or not isinstance(k, int):
            raise InvalidParameterError(f"kernel_size must be an integer, got {type(k).__name__}.")
        if k < 1 or k > 51 or k % 2 == 0:
            raise InvalidParameterError(f"kernel_size must be an odd integer in [1, 51], got {k}.")
        return {"kernel_size": k}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng  # Deterministic spatial filter
        k = params["kernel_size"]
        if k == 1:
            return image
        size: tuple[int, ...] = (k, k, 1) if image.ndim == 3 else (k, k)
        filtered = median_filter(image, size=size, mode="reflect")
        result: np.ndarray = np.clip(filtered.astype(np.float32), 0.0, 1.0).astype(
            np.float32, copy=False
        )
        return result
