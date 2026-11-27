"""Gaussian spatial blur corruption."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class GaussianBlur(BaseCorruption):
    """Isotropic 2D Gaussian low-pass spatial blur."""

    name = "gaussian_blur"
    category = "blur"
    description = "Isotropic Gaussian blur attenuating high spatial frequencies."
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"sigma": 0.8},
                calibration_note="Slight softening of fine pixel edges.",
                measurable_target="sigma=0.8 px",
            ),
            2: SeveritySpec(
                level=2,
                params={"sigma": 1.5},
                calibration_note="Mild blur attenuating high-frequency textures.",
                measurable_target="sigma=1.5 px",
            ),
            3: SeveritySpec(
                level=3,
                params={"sigma": 2.5},
                calibration_note="Moderate blur reducing edge sharpness noticeably.",
                measurable_target="sigma=2.5 px",
            ),
            4: SeveritySpec(
                level=4,
                params={"sigma": 4.0},
                calibration_note="Strong blur preserving only coarse structures.",
                measurable_target="sigma=4.0 px",
            ),
            5: SeveritySpec(
                level=5,
                params={"sigma": 6.0},
                calibration_note="Severe blur heavily attenuating spatial detail.",
                measurable_target="sigma=6.0 px",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        sigma = float(params["sigma"])
        if not np.isfinite(sigma) or sigma < 0.0 or sigma > 50.0:
            raise InvalidParameterError(f"sigma must be finite and in [0.0, 50.0], got {sigma}.")
        return {"sigma": sigma}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng  # Deterministic spatial filter
        sigma = params["sigma"]
        if sigma == 0.0:
            return image
        blurred = cv2.GaussianBlur(
            image,
            ksize=(0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT_101,
        )
        return np.clip(blurred.astype(np.float32), 0.0, 1.0)
