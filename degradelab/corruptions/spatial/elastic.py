"""Smooth elastic displacement field distortion."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class ElasticTransform(BaseCorruption):
    """Smooth local geometric warping via Gaussian-smoothed displacement fields."""

    name = "elastic_transform"
    category = "spatial"
    description = (
        "Applies smooth non-rigid elastic warping using Gaussian-filtered displacement fields."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True
    transforms_alpha = True
    reference = "Simard et al. 2003 elastic distortion; DegradeLab relative-scale schedule"

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"alpha_frac": 0.08, "sigma_frac": 0.08},
                calibration_note="Subtle local elastic wave distortion.",
                measurable_target="alpha_frac=0.08, sigma_frac=0.08",
            ),
            2: SeveritySpec(
                level=2,
                params={"alpha_frac": 0.16, "sigma_frac": 0.08},
                calibration_note="Mild local geometric bending.",
                measurable_target="alpha_frac=0.16, sigma_frac=0.08",
            ),
            3: SeveritySpec(
                level=3,
                params={"alpha_frac": 0.28, "sigma_frac": 0.08},
                calibration_note="Moderate non-rigid distortion.",
                measurable_target="alpha_frac=0.28, sigma_frac=0.08",
            ),
            4: SeveritySpec(
                level=4,
                params={"alpha_frac": 0.42, "sigma_frac": 0.07},
                calibration_note="Strong elastic warping deforming edges.",
                measurable_target="alpha_frac=0.42, sigma_frac=0.07",
            ),
            5: SeveritySpec(
                level=5,
                params={"alpha_frac": 0.58, "sigma_frac": 0.06},
                calibration_note="Severe elastic distortion heavily warping geometry.",
                measurable_target="alpha_frac=0.58, sigma_frac=0.06",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        alpha_frac = float(params["alpha_frac"])
        sigma_frac = float(params["sigma_frac"])
        if not np.isfinite(alpha_frac) or alpha_frac < 0.0 or alpha_frac > 2.0:
            raise InvalidParameterError(
                f"alpha_frac must be finite and in [0.0, 2.0], got {alpha_frac}."
            )
        if not np.isfinite(sigma_frac) or sigma_frac <= 0.0 or sigma_frac > 1.0:
            raise InvalidParameterError(
                f"sigma_frac must be finite and in (0.0, 1.0], got {sigma_frac}."
            )
        return {"alpha_frac": alpha_frac, "sigma_frac": sigma_frac}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        alpha_frac = params["alpha_frac"]
        height, width = image.shape[:2]
        if alpha_frac == 0.0 or height <= 1 or width <= 1:
            return image

        min_dim = float(min(height, width))
        sigma = max(1.0, min_dim * params["sigma_frac"])
        alpha = min_dim * alpha_frac

        dx = gaussian_filter(
            rng.uniform(-1.0, 1.0, size=(height, width)).astype(np.float32),
            sigma=sigma,
            mode="reflect",
        )
        dy = gaussian_filter(
            rng.uniform(-1.0, 1.0, size=(height, width)).astype(np.float32),
            sigma=sigma,
            mode="reflect",
        )
        dx = (dx * np.float32(alpha)).astype(np.float32)
        dy = (dy * np.float32(alpha)).astype(np.float32)

        grid_x, grid_y = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        map_x = (grid_x + dx).astype(np.float32)
        map_y = (grid_y + dy).astype(np.float32)

        warped = cv2.remap(
            image,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        result: np.ndarray = np.clip(warped.astype(np.float32), 0.0, 1.0).astype(
            np.float32, copy=False
        )
        return result
