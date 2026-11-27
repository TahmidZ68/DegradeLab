"""Resolution downscaling and upscaling degradation."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption

_INTERPOLATION_MAP: dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos": cv2.INTER_LANCZOS4,
}


@register_corruption
class ResolutionDownscale(BaseCorruption):
    """Low-resolution simulation via spatial downscaling and optional upscaling back."""

    name = "resolution_downscale"
    category = "resolution"
    description = (
        "Reduces effective spatial resolution by downscaling and optionally "
        "upscaling back to the original dimensions."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={
                    "scale_factor": 0.75,
                    "down_interpolation": "area",
                    "up_interpolation": "bilinear",
                    "preserve_dimensions": True,
                },
                calibration_note="75% linear resolution (~56% effective pixel count).",
                measurable_target="scale_factor=0.75",
            ),
            2: SeveritySpec(
                level=2,
                params={
                    "scale_factor": 0.55,
                    "down_interpolation": "area",
                    "up_interpolation": "bilinear",
                    "preserve_dimensions": True,
                },
                calibration_note="55% linear resolution (~30% effective pixel count).",
                measurable_target="scale_factor=0.55",
            ),
            3: SeveritySpec(
                level=3,
                params={
                    "scale_factor": 0.40,
                    "down_interpolation": "area",
                    "up_interpolation": "bilinear",
                    "preserve_dimensions": True,
                },
                calibration_note="40% linear resolution (16% effective pixel count).",
                measurable_target="scale_factor=0.40",
            ),
            4: SeveritySpec(
                level=4,
                params={
                    "scale_factor": 0.25,
                    "down_interpolation": "area",
                    "up_interpolation": "bilinear",
                    "preserve_dimensions": True,
                },
                calibration_note="25% linear resolution (6.25% effective pixel count).",
                measurable_target="scale_factor=0.25",
            ),
            5: SeveritySpec(
                level=5,
                params={
                    "scale_factor": 0.15,
                    "down_interpolation": "area",
                    "up_interpolation": "bilinear",
                    "preserve_dimensions": True,
                },
                calibration_note="15% linear resolution (~2.25% effective pixel count).",
                measurable_target="scale_factor=0.15",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        scale = float(params["scale_factor"])
        if not np.isfinite(scale) or scale <= 0.0 or scale > 1.0:
            raise InvalidParameterError(
                f"scale_factor must be finite and in (0.0, 1.0], got {scale}."
            )
        down_interp = str(params.get("down_interpolation", "area")).lower()
        up_interp = str(params.get("up_interpolation", "bilinear")).lower()
        if down_interp not in _INTERPOLATION_MAP:
            raise InvalidParameterError(
                f"Unsupported down_interpolation '{down_interp}'. "
                f"Allowed: {sorted(_INTERPOLATION_MAP)}."
            )
        if up_interp not in _INTERPOLATION_MAP:
            raise InvalidParameterError(
                f"Unsupported up_interpolation '{up_interp}'. "
                f"Allowed: {sorted(_INTERPOLATION_MAP)}."
            )
        preserve = params.get("preserve_dimensions", True)
        if not isinstance(preserve, bool):
            raise InvalidParameterError("preserve_dimensions must be a boolean.")
        return {
            "scale_factor": scale,
            "down_interpolation": down_interp,
            "up_interpolation": up_interp,
            "preserve_dimensions": preserve,
        }

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng  # Deterministic resampling
        height, width = image.shape[:2]
        scale = params["scale_factor"]
        if scale == 1.0:
            return image

        new_w = max(1, round(width * scale))
        new_h = max(1, round(height * scale))

        down = cv2.resize(
            image,
            (new_w, new_h),
            interpolation=_INTERPOLATION_MAP[params["down_interpolation"]],
        )
        if not params["preserve_dimensions"]:
            return np.clip(down.astype(np.float32), 0.0, 1.0)

        up = cv2.resize(
            down,
            (width, height),
            interpolation=_INTERPOLATION_MAP[params["up_interpolation"]],
        )
        return np.clip(up.astype(np.float32), 0.0, 1.0)
