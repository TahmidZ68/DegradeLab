"""Salt-and-pepper bipolar impulse noise corruption."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class SaltAndPepperNoise(BaseCorruption):
    """Bipolar impulse noise replacing a fraction of pixels with 0.0 or 1.0."""

    name = "salt_and_pepper_noise"
    category = "noise"
    description = (
        "Bipolar impulse noise setting sampled pixels/channels to minimum (0) or maximum (1)."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True
    reference = "Gonzalez & Woods, Digital Image Processing (salt-and-pepper model)"

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"amount": 0.005, "salt_ratio": 0.5, "per_channel": False},
                calibration_note="0.5% pixels corrupted to black/white impulses.",
                measurable_target="amount=0.005",
            ),
            2: SeveritySpec(
                level=2,
                params={"amount": 0.015, "salt_ratio": 0.5, "per_channel": False},
                calibration_note="1.5% pixels corrupted to black/white impulses.",
                measurable_target="amount=0.015",
            ),
            3: SeveritySpec(
                level=3,
                params={"amount": 0.035, "salt_ratio": 0.5, "per_channel": False},
                calibration_note="3.5% pixels corrupted to black/white impulses.",
                measurable_target="amount=0.035",
            ),
            4: SeveritySpec(
                level=4,
                params={"amount": 0.070, "salt_ratio": 0.5, "per_channel": False},
                calibration_note="7.0% pixels corrupted to black/white impulses.",
                measurable_target="amount=0.070",
            ),
            5: SeveritySpec(
                level=5,
                params={"amount": 0.120, "salt_ratio": 0.5, "per_channel": False},
                calibration_note="12.0% pixels corrupted to black/white impulses.",
                measurable_target="amount=0.120",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        amount = float(params["amount"])
        salt_ratio = float(params.get("salt_ratio", 0.5))
        per_channel = params.get("per_channel", False)
        if not np.isfinite(amount) or amount < 0.0 or amount > 1.0:
            raise InvalidParameterError(f"amount must be in [0.0, 1.0], got {amount}.")
        if not np.isfinite(salt_ratio) or salt_ratio < 0.0 or salt_ratio > 1.0:
            raise InvalidParameterError(f"salt_ratio must be in [0.0, 1.0], got {salt_ratio}.")
        if not isinstance(per_channel, bool):
            raise InvalidParameterError("per_channel must be a boolean.")
        return {"amount": amount, "salt_ratio": salt_ratio, "per_channel": per_channel}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        amount = params["amount"]
        if amount == 0.0:
            return image

        out = image.copy()
        mask_shape = image.shape if (params["per_channel"] or image.ndim == 2) else image.shape[:2]
        draw = rng.random(mask_shape)
        salt_thresh = amount * params["salt_ratio"]

        salt_mask = draw < salt_thresh
        pepper_mask = (draw >= salt_thresh) & (draw < amount)
        out[salt_mask] = 1.0
        out[pepper_mask] = 0.0
        return out
