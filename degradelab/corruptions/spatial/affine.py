"""Controlled 2D affine geometric transformation."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class AffineTransform(BaseCorruption):
    """Controlled 2D affine distortion combining rotation, translation, scale, and shear."""

    name = "affine_transform"
    category = "spatial"
    description = (
        "Applies randomized bounded 2D affine transformation (rotation, shift, scale, shear)."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True
    transforms_alpha = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={
                    "max_rotation_deg": 4.0,
                    "max_translate_frac": 0.03,
                    "max_scale_delta": 0.04,
                    "max_shear_deg": 2.0,
                    "border_mode": "reflect",
                },
                calibration_note="Minor geometric jitter (+/-4 deg rotation, 3% shift).",
                measurable_target="max_rotation_deg=4.0, max_translate_frac=0.03",
            ),
            2: SeveritySpec(
                level=2,
                params={
                    "max_rotation_deg": 9.0,
                    "max_translate_frac": 0.06,
                    "max_scale_delta": 0.08,
                    "max_shear_deg": 4.5,
                    "border_mode": "reflect",
                },
                calibration_note="Mild affine warp (+/-9 deg rotation, 6% shift).",
                measurable_target="max_rotation_deg=9.0, max_translate_frac=0.06",
            ),
            3: SeveritySpec(
                level=3,
                params={
                    "max_rotation_deg": 16.0,
                    "max_translate_frac": 0.10,
                    "max_scale_delta": 0.14,
                    "max_shear_deg": 8.0,
                    "border_mode": "reflect",
                },
                calibration_note="Moderate affine distortion (+/-16 deg rotation, 10% shift).",
                measurable_target="max_rotation_deg=16.0, max_translate_frac=0.10",
            ),
            4: SeveritySpec(
                level=4,
                params={
                    "max_rotation_deg": 25.0,
                    "max_translate_frac": 0.15,
                    "max_scale_delta": 0.20,
                    "max_shear_deg": 12.0,
                    "border_mode": "reflect",
                },
                calibration_note="Strong affine distortion (+/-25 deg rotation, 15% shift).",
                measurable_target="max_rotation_deg=25.0, max_translate_frac=0.15",
            ),
            5: SeveritySpec(
                level=5,
                params={
                    "max_rotation_deg": 35.0,
                    "max_translate_frac": 0.20,
                    "max_scale_delta": 0.28,
                    "max_shear_deg": 16.0,
                    "border_mode": "reflect",
                },
                calibration_note="Severe affine distortion (+/-35 deg rotation, 20% shift).",
                measurable_target="max_rotation_deg=35.0, max_translate_frac=0.20",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        rot = float(params["max_rotation_deg"])
        trans = float(params["max_translate_frac"])
        scale_d = float(params.get("max_scale_delta", 0.0))
        shear = float(params.get("max_shear_deg", 0.0))
        border_mode = str(params.get("border_mode", "reflect")).lower()

        if not np.isfinite(rot) or rot < 0.0 or rot > 180.0:
            raise InvalidParameterError(f"max_rotation_deg must be in [0, 180], got {rot}.")
        if not np.isfinite(trans) or trans < 0.0 or trans > 0.5:
            raise InvalidParameterError(f"max_translate_frac must be in [0, 0.5], got {trans}.")
        if not np.isfinite(scale_d) or scale_d < 0.0 or scale_d >= 0.9:
            raise InvalidParameterError(f"max_scale_delta must be in [0, 0.9), got {scale_d}.")
        if not np.isfinite(shear) or shear < 0.0 or shear > 45.0:
            raise InvalidParameterError(f"max_shear_deg must be in [0, 45], got {shear}.")
        if border_mode not in ("reflect", "constant", "replicate"):
            raise InvalidParameterError(
                f"border_mode must be 'reflect', 'constant', or 'replicate', got {border_mode!r}."
            )
        return {
            "max_rotation_deg": rot,
            "max_translate_frac": trans,
            "max_scale_delta": scale_d,
            "max_shear_deg": shear,
            "border_mode": border_mode,
        }

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        height, width = image.shape[:2]
        if height <= 1 or width <= 1:
            return image

        angle = float(rng.uniform(-params["max_rotation_deg"], params["max_rotation_deg"]))
        tx = float(rng.uniform(-params["max_translate_frac"], params["max_translate_frac"])) * width
        ty = float(
            rng.uniform(-params["max_translate_frac"], params["max_translate_frac"])
        ) * height
        scale = 1.0 + float(rng.uniform(-params["max_scale_delta"], params["max_scale_delta"]))
        shear_rad = np.deg2rad(
            float(rng.uniform(-params["max_shear_deg"], params["max_shear_deg"]))
        )

        center = (width / 2.0, height / 2.0)
        mat = cv2.getRotationMatrix2D(center, angle, scale)
        # Apply horizontal shear around center
        if shear_rad != 0.0:
            shear_val = float(np.tan(shear_rad))
            mat[0, 1] += shear_val * mat[0, 0]
            mat[1, 1] += shear_val * mat[1, 0]
            mat[0, 2] -= shear_val * center[1] * mat[0, 0]
            mat[1, 2] -= shear_val * center[1] * mat[1, 0]
        mat[0, 2] += tx
        mat[1, 2] += ty

        bmode = params["border_mode"]
        cv_border = (
            cv2.BORDER_CONSTANT
            if bmode == "constant"
            else (cv2.BORDER_REPLICATE if bmode == "replicate" else cv2.BORDER_REFLECT_101)
        )
        warped = cv2.warpAffine(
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
