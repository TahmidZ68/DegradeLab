"""Synthetic frost/ice crystal lens occlusion degradation."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class Frost(BaseCorruption):
    """Synthetic frost crystals and translucent ice film over the camera view."""

    name = "frost"
    category = "weather"
    description = (
        "Controlled synthetic approximation of frost/ice crystals scattering light "
        "across the image."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True
    reference = (
        "Synthetic frost overlay (Hendrycks & Dietterich 2019 concept; DegradeLab procedural model)"
    )

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"opacity": 0.18, "blur_sigma": 0.8},
                calibration_note="Light frost haze (18% crystalline veil).",
                measurable_target="opacity=0.18",
            ),
            2: SeveritySpec(
                level=2,
                params={"opacity": 0.32, "blur_sigma": 1.2},
                calibration_note="Mild frost coating edges and textures (32% veil).",
                measurable_target="opacity=0.32",
            ),
            3: SeveritySpec(
                level=3,
                params={"opacity": 0.48, "blur_sigma": 1.6},
                calibration_note="Moderate frost obscuring contrast (48% veil).",
                measurable_target="opacity=0.48",
            ),
            4: SeveritySpec(
                level=4,
                params={"opacity": 0.65, "blur_sigma": 2.2},
                calibration_note="Heavy frost buildup (65% veil).",
                measurable_target="opacity=0.65",
            ),
            5: SeveritySpec(
                level=5,
                params={"opacity": 0.80, "blur_sigma": 2.8},
                calibration_note="Severe frosted lens scattering most details (80% veil).",
                measurable_target="opacity=0.80",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        opacity = float(params["opacity"])
        blur_sigma = float(params.get("blur_sigma", 1.5))
        if not np.isfinite(opacity) or opacity < 0.0 or opacity > 0.95:
            raise InvalidParameterError(
                f"opacity must be finite and in [0.0, 0.95], got {opacity}."
            )
        if not np.isfinite(blur_sigma) or blur_sigma < 0.0 or blur_sigma > 15.0:
            raise InvalidParameterError(
                f"blur_sigma must be finite and in [0.0, 15.0], got {blur_sigma}."
            )
        return {"opacity": opacity, "blur_sigma": blur_sigma}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        opacity = params["opacity"]
        if opacity == 0.0:
            return image

        height, width = image.shape[:2]
        # Frosted optical blur of underlying scene
        blurred = (
            cv2.GaussianBlur(
                image,
                ksize=(0, 0),
                sigmaX=params["blur_sigma"],
                sigmaY=params["blur_sigma"],
                borderType=cv2.BORDER_REFLECT_101,
            ).astype(np.float32)
            if params["blur_sigma"] > 0.0
            else image
        )

        # Multi-scale crystalline texture (fine ice crystals + coarse frost patches)
        fine = rng.uniform(0.65, 1.0, size=(height, width)).astype(np.float32)
        coarse_h = max(2, min(height, 12))
        coarse_w = max(2, min(width, 12))
        coarse_low = rng.uniform(0.4, 1.0, size=(coarse_h, coarse_w)).astype(np.float32)
        coarse = cv2.resize(coarse_low, (width, height), interpolation=cv2.INTER_CUBIC).astype(
            np.float32
        )
        crystal_2d = np.clip(0.45 * fine + 0.55 * coarse, 0.0, 1.0)

        if image.ndim == 3:
            crystal = np.stack(
                [crystal_2d * 0.94, crystal_2d * 0.97, crystal_2d * 1.0],
                axis=2,
            )
        else:
            crystal = crystal_2d

        frosted = blurred * np.float32(1.0 - opacity) + crystal * np.float32(opacity)
        result: np.ndarray = np.clip(frosted, 0.0, 1.0).astype(np.float32, copy=False)
        return result
