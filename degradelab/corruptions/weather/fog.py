"""Synthetic atmospheric fog degradation."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


def _generate_mist_field(
    height: int,
    width: int,
    rng: np.random.Generator,
    turbulence: float,
) -> np.ndarray:
    """Create a smooth multi-scale spatial mist field in ``[0, 1]``."""
    if turbulence == 0.0:
        return np.ones((height, width), dtype=np.float32)

    field = np.zeros((height, width), dtype=np.float32)
    weights = (0.55, 0.30, 0.15)
    grid_scales = (4, 8, 16)
    for weight, grid in zip(weights, grid_scales, strict=True):
        coarse_h = max(2, min(height, grid))
        coarse_w = max(2, min(width, grid))
        noise = rng.uniform(0.0, 1.0, size=(coarse_h, coarse_w)).astype(np.float32)
        upsampled = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
        field += np.float32(weight) * np.clip(upsampled, 0.0, 1.0)

    f_min = float(np.min(field))
    f_max = float(np.max(field))
    field = (field - f_min) / max(1e-6, f_max - f_min)
    result: np.ndarray = ((1.0 - turbulence) + turbulence * field).astype(np.float32)
    return result


@register_corruption
class Fog(BaseCorruption):
    """Synthetic atmospheric fog via veiling airlight and spatially varying attenuation."""

    name = "fog"
    category = "weather"
    description = (
        "Controlled approximation of atmospheric fog using transmission attenuation "
        "and veiling airlight."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"density": 0.18, "airlight": 0.85, "turbulence": 0.35},
                calibration_note="Light morning mist; slight contrast loss.",
                measurable_target="density=0.18, airlight=0.85",
            ),
            2: SeveritySpec(
                level=2,
                params={"density": 0.32, "airlight": 0.86, "turbulence": 0.40},
                calibration_note="Mild fog reducing mid-contrast visibility.",
                measurable_target="density=0.32, airlight=0.86",
            ),
            3: SeveritySpec(
                level=3,
                params={"density": 0.48, "airlight": 0.88, "turbulence": 0.45},
                calibration_note="Moderate fog noticeably washing out scene contrast.",
                measurable_target="density=0.48, airlight=0.88",
            ),
            4: SeveritySpec(
                level=4,
                params={"density": 0.65, "airlight": 0.90, "turbulence": 0.50},
                calibration_note="Dense fog heavily obscuring fine detail.",
                measurable_target="density=0.65, airlight=0.90",
            ),
            5: SeveritySpec(
                level=5,
                params={"density": 0.82, "airlight": 0.92, "turbulence": 0.55},
                calibration_note="Heavy fog leaving only strong silhouettes visible.",
                measurable_target="density=0.82, airlight=0.92",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        density = float(params["density"])
        airlight = float(params.get("airlight", 0.88))
        turbulence = float(params.get("turbulence", 0.45))
        if not np.isfinite(density) or density < 0.0 or density > 0.98:
            raise InvalidParameterError(
                f"density must be finite and in [0.0, 0.98], got {density}."
            )
        if not np.isfinite(airlight) or airlight < 0.0 or airlight > 1.0:
            raise InvalidParameterError(
                f"airlight must be finite and in [0.0, 1.0], got {airlight}."
            )
        if not np.isfinite(turbulence) or turbulence < 0.0 or turbulence > 1.0:
            raise InvalidParameterError(
                f"turbulence must be finite and in [0.0, 1.0], got {turbulence}."
            )
        return {"density": density, "airlight": airlight, "turbulence": turbulence}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        density = params["density"]
        if density == 0.0:
            return image

        height, width = image.shape[:2]
        mist = _generate_mist_field(height, width, rng, params["turbulence"])
        transmission = np.clip(1.0 - density * mist, 0.02, 1.0).astype(np.float32)
        if image.ndim == 3:
            transmission = transmission[:, :, np.newaxis]

        airlight = np.float32(params["airlight"])
        foggy = image * transmission + airlight * (np.float32(1.0) - transmission)
        result: np.ndarray = np.clip(foggy, 0.0, 1.0).astype(np.float32, copy=False)
        return result
