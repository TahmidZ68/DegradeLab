"""Controlled additive brightness shift corruption."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class Brightness(BaseCorruption):
    """Additive luminance shift simulating brighter or darker sensor exposure."""

    name = "brightness"
    category = "lighting"
    description = "Additive brightness shift across normalized pixel intensities."
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"delta": 0.08, "direction": "brighten"},
                calibration_note="Slight luminance offset (+0.08).",
                measurable_target="delta=0.08",
            ),
            2: SeveritySpec(
                level=2,
                params={"delta": 0.16, "direction": "brighten"},
                calibration_note="Mild luminance offset (+0.16).",
                measurable_target="delta=0.16",
            ),
            3: SeveritySpec(
                level=3,
                params={"delta": 0.24, "direction": "brighten"},
                calibration_note="Moderate luminance offset (+0.24).",
                measurable_target="delta=0.24",
            ),
            4: SeveritySpec(
                level=4,
                params={"delta": 0.34, "direction": "brighten"},
                calibration_note="Strong luminance offset (+0.34).",
                measurable_target="delta=0.34",
            ),
            5: SeveritySpec(
                level=5,
                params={"delta": 0.44, "direction": "brighten"},
                calibration_note="Severe luminance shift (+0.44) inducing highlight clipping.",
                measurable_target="delta=0.44",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        delta = float(params["delta"])
        direction = str(params.get("direction", "brighten")).lower()
        if not np.isfinite(delta) or abs(delta) > 1.0:
            raise InvalidParameterError(
                f"delta must be finite and in [-1.0, 1.0], got {delta}."
            )
        if direction not in ("brighten", "darken", "random", "signed"):
            raise InvalidParameterError(
                f"direction must be 'brighten', 'darken', 'random', or 'signed', got {direction!r}."
            )
        return {"delta": delta, "direction": direction}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        direction = params["direction"]
        mag = params["delta"]
        if direction == "signed":
            shift = mag
        elif direction == "brighten":
            shift = abs(mag)
        elif direction == "darken":
            shift = -abs(mag)
        else:
            sign = 1.0 if rng.random() >= 0.5 else -1.0
            shift = sign * abs(mag)

        result: np.ndarray = np.clip(image + np.float32(shift), 0.0, 1.0).astype(
            np.float32, copy=False
        )
        return result
