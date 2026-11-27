"""Random-valued impulse noise corruption."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class ImpulseNoise(BaseCorruption):
    """Random-valued impulse noise replacing sampled entries with Uniform[0, 1] values."""

    name = "impulse_noise"
    category = "noise"
    description = (
        "Random-valued impulse noise replacing sampled channels with uniform [0, 1] spikes."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True
    reference = (
        "Random-valued impulse model; conceptually distinct from Hendrycks & Dietterich 2019 S&P"
    )

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"rate": 0.01, "per_channel": True},
                calibration_note="1% entries replaced with uniform random spikes.",
                measurable_target="rate=0.01",
            ),
            2: SeveritySpec(
                level=2,
                params={"rate": 0.03, "per_channel": True},
                calibration_note="3% entries replaced with uniform random spikes.",
                measurable_target="rate=0.03",
            ),
            3: SeveritySpec(
                level=3,
                params={"rate": 0.06, "per_channel": True},
                calibration_note="6% entries replaced with uniform random spikes.",
                measurable_target="rate=0.06",
            ),
            4: SeveritySpec(
                level=4,
                params={"rate": 0.12, "per_channel": True},
                calibration_note="12% entries replaced with uniform random spikes.",
                measurable_target="rate=0.12",
            ),
            5: SeveritySpec(
                level=5,
                params={"rate": 0.20, "per_channel": True},
                calibration_note="20% entries replaced with uniform random spikes.",
                measurable_target="rate=0.20",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        rate = float(params["rate"])
        per_channel = params.get("per_channel", True)
        if not np.isfinite(rate) or rate < 0.0 or rate > 1.0:
            raise InvalidParameterError(f"rate must be finite and in [0.0, 1.0], got {rate}.")
        if not isinstance(per_channel, bool):
            raise InvalidParameterError("per_channel must be a boolean.")
        return {"rate": rate, "per_channel": per_channel}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        rate = params["rate"]
        if rate == 0.0:
            return image
        out = image.copy()
        if params["per_channel"] or image.ndim == 2:
            mask = rng.random(image.shape) < rate
            spikes = rng.uniform(0.0, 1.0, size=image.shape).astype(np.float32)
            out[mask] = spikes[mask]
        else:
            mask_2d = rng.random(image.shape[:2]) < rate
            spikes = rng.uniform(0.0, 1.0, size=image.shape).astype(np.float32)
            out[mask_2d] = spikes[mask_2d]
        return out
