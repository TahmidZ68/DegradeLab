"""Controlled projective perspective warp distortion."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class PerspectiveTransform(BaseCorruption):
    """Projective homography distortion perturbing image corners deterministically."""

    name = "perspective_transform"
    category = "spatial"
    description = "Applies a bounded projective homography warp simulating camera tilt."
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True
    transforms_alpha = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"distortion_scale": 0.05, "border_mode": "reflect"},
                calibration_note="Slight viewpoint tilt (5% corner perturbation).",
                measurable_target="distortion_scale=0.05",
            ),
            2: SeveritySpec(
                level=2,
                params={"distortion_scale": 0.10, "border_mode": "reflect"},
                calibration_note="Mild projective skew (10% corner perturbation).",
                measurable_target="distortion_scale=0.10",
            ),
            3: SeveritySpec(
                level=3,
                params={"distortion_scale": 0.16, "border_mode": "reflect"},
                calibration_note="Moderate perspective distortion (16% corner perturbation).",
                measurable_target="distortion_scale=0.16",
            ),
            4: SeveritySpec(
                level=4,
                params={"distortion_scale": 0.23, "border_mode": "reflect"},
                calibration_note="Strong perspective warp (23% corner perturbation).",
                measurable_target="distortion_scale=0.23",
            ),
            5: SeveritySpec(
                level=5,
                params={"distortion_scale": 0.30, "border_mode": "reflect"},
                calibration_note="Severe perspective homography distortion (30% perturbation).",
                measurable_target="distortion_scale=0.30",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        scale = float(params["distortion_scale"])
        border_mode = str(params.get("border_mode", "reflect")).lower()
        if not np.isfinite(scale) or scale < 0.0 or scale > 0.45:
            raise InvalidParameterError(
                f"distortion_scale must be finite and in [0.0, 0.45], got {scale}."
            )
        if border_mode not in ("reflect", "constant", "replicate"):
            raise InvalidParameterError(
                f"border_mode must be 'reflect', 'constant', or 'replicate', got {border_mode!r}."
            )
        return {"distortion_scale": scale, "border_mode": border_mode}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        scale = params["distortion_scale"]
        height, width = image.shape[:2]
        if scale == 0.0 or height <= 2 or width <= 2:
            return image

        src = np.array(
            [
                [0.0, 0.0],
                [width - 1.0, 0.0],
                [width - 1.0, height - 1.0],
                [0.0, height - 1.0],
            ],
            dtype=np.float32,
        )
        max_dx = scale * (width / 2.0)
        max_dy = scale * (height / 2.0)
        offsets = np.column_stack(
            [
                rng.uniform(-max_dx, max_dx, size=4),
                rng.uniform(-max_dy, max_dy, size=4),
            ]
        ).astype(np.float32)
        dst = src + offsets

        mat = cv2.getPerspectiveTransform(src, dst)
        bmode = params["border_mode"]
        cv_border = (
            cv2.BORDER_CONSTANT
            if bmode == "constant"
            else (cv2.BORDER_REPLICATE if bmode == "replicate" else cv2.BORDER_REFLECT_101)
        )
        warped = cv2.warpPerspective(
            image,
            mat,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv_border,
            borderValue=0.0,
        )
        result: np.ndarray = np.clip(warped.astype(np.float32), 0.0, 1.0).astype(
            np.float32, copy=False
        )
        return result
