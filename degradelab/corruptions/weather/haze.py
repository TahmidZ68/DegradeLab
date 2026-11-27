"""Atmospheric haze scattering approximation."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class Haze(BaseCorruption):
    """Atmospheric scattering haze with vertical depth gradient and cool airlight tint."""

    name = "haze"
    category = "weather"
    description = (
        "Controlled approximation of atmospheric haze combining distance-weighted "
        "scattering attenuation and cool-gray airlight."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True
    reference = "Koschmieder atmospheric scattering model I(x) = J(x)t(x) + A(1 - t(x))"

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"strength": 0.16, "vertical_gradient": 0.35},
                calibration_note="Light distant atmospheric haze.",
                measurable_target="strength=0.16",
            ),
            2: SeveritySpec(
                level=2,
                params={"strength": 0.30, "vertical_gradient": 0.35},
                calibration_note="Mild daytime haze softening far contrast.",
                measurable_target="strength=0.30",
            ),
            3: SeveritySpec(
                level=3,
                params={"strength": 0.45, "vertical_gradient": 0.35},
                calibration_note="Moderate haze reducing mid/high-contrast visibility.",
                measurable_target="strength=0.45",
            ),
            4: SeveritySpec(
                level=4,
                params={"strength": 0.62, "vertical_gradient": 0.35},
                calibration_note="Dense atmospheric haze.",
                measurable_target="strength=0.62",
            ),
            5: SeveritySpec(
                level=5,
                params={"strength": 0.78, "vertical_gradient": 0.35},
                calibration_note="Heavy haze leaving low scene contrast.",
                measurable_target="strength=0.78",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        strength = float(params["strength"])
        grad = float(params.get("vertical_gradient", 0.35))
        if not np.isfinite(strength) or strength < 0.0 or strength > 0.95:
            raise InvalidParameterError(
                f"strength must be finite and in [0.0, 0.95], got {strength}."
            )
        if not np.isfinite(grad) or grad < 0.0 or grad > 1.0:
            raise InvalidParameterError(
                f"vertical_gradient must be finite and in [0.0, 1.0], got {grad}."
            )
        return {"strength": strength, "vertical_gradient": grad}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng  # Deterministic atmospheric gradient
        strength = params["strength"]
        if strength == 0.0:
            return image

        height = image.shape[0]
        grad = params["vertical_gradient"]
        # Stronger scattering near top/horizon (row 0 -> 1.0, bottom -> 1.0 - grad)
        vert = np.linspace(1.0, 1.0 - grad, height, dtype=np.float32)[:, None]
        scattering = np.clip(np.float32(strength) * vert, 0.0, 0.98)
        transmission = (np.float32(1.0) - scattering).astype(np.float32)

        if image.ndim == 3:
            transmission = transmission[:, :, np.newaxis]
            airlight: np.ndarray | np.float32 = np.array([0.82, 0.86, 0.92], dtype=np.float32)
        else:
            airlight = np.float32(0.86)

        hazy = image * transmission + airlight * (np.float32(1.0) - transmission)
        result: np.ndarray = np.clip(hazy, 0.0, 1.0).astype(np.float32, copy=False)
        return result
