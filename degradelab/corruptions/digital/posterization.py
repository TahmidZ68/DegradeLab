"""Per-channel tone posterization corruption."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class Posterization(BaseCorruption):
    """Uniform per-channel tone posterization reducing discrete intensity levels."""

    name = "posterization"
    category = "digital"
    description = "Quantizes each channel independently to a fixed number of tone levels."
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"levels": 24},
                calibration_note="24 tone levels per channel.",
                measurable_target="levels=24",
            ),
            2: SeveritySpec(
                level=2,
                params={"levels": 12},
                calibration_note="12 tone levels per channel.",
                measurable_target="levels=12",
            ),
            3: SeveritySpec(
                level=3,
                params={"levels": 6},
                calibration_note="6 tone levels per channel (clear poster contour edges).",
                measurable_target="levels=6",
            ),
            4: SeveritySpec(
                level=4,
                params={"levels": 4},
                calibration_note="4 tone levels per channel.",
                measurable_target="levels=4",
            ),
            5: SeveritySpec(
                level=5,
                params={"levels": 2},
                calibration_note="2 binary tone levels per channel.",
                measurable_target="levels=2",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        levels = params["levels"]
        if isinstance(levels, bool) or not isinstance(levels, int) or levels < 2 or levels > 256:
            raise InvalidParameterError(
                f"levels must be an integer in [2, 256], got {levels!r}."
            )
        return {"levels": levels}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng  # Deterministic tone stepping
        steps = np.float32(params["levels"] - 1)
        quantized = np.round(image * steps) / steps
        result: np.ndarray = np.clip(quantized, 0.0, 1.0).astype(np.float32, copy=False)
        return result
