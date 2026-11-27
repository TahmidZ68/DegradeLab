"""Radial optical zoom blur corruption."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class ZoomBlur(BaseCorruption):
    """Radial zoom blur averaging center-cropped magnified views."""

    name = "zoom_blur"
    category = "blur"
    description = "Radial zoom blur simulating focal-length change during exposure."
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True
    reference = "Radial zoom blur (Hendrycks & Dietterich 2019 concept; DegradeLab schedule)"

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"max_zoom": 1.08, "num_steps": 6},
                calibration_note="Subtle radial zoom streak (max_zoom=1.08).",
                measurable_target="max_zoom=1.08",
            ),
            2: SeveritySpec(
                level=2,
                params={"max_zoom": 1.15, "num_steps": 8},
                calibration_note="Mild radial zoom blur (max_zoom=1.15).",
                measurable_target="max_zoom=1.15",
            ),
            3: SeveritySpec(
                level=3,
                params={"max_zoom": 1.24, "num_steps": 10},
                calibration_note="Moderate radial zoom blur (max_zoom=1.24).",
                measurable_target="max_zoom=1.24",
            ),
            4: SeveritySpec(
                level=4,
                params={"max_zoom": 1.34, "num_steps": 12},
                calibration_note="Strong radial zoom smear (max_zoom=1.34).",
                measurable_target="max_zoom=1.34",
            ),
            5: SeveritySpec(
                level=5,
                params={"max_zoom": 1.46, "num_steps": 14},
                calibration_note="Severe radial zoom blur (max_zoom=1.46).",
                measurable_target="max_zoom=1.46",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        max_zoom = float(params["max_zoom"])
        num_steps = params.get("num_steps", 8)
        if not np.isfinite(max_zoom) or max_zoom < 1.0 or max_zoom > 3.0:
            raise InvalidParameterError(
                f"max_zoom must be finite and in [1.0, 3.0], got {max_zoom}."
            )
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 2:
            raise InvalidParameterError(f"num_steps must be an integer >= 2, got {num_steps!r}.")
        return {"max_zoom": max_zoom, "num_steps": num_steps}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng  # Deterministic radial accumulation
        max_zoom = params["max_zoom"]
        if max_zoom == 1.0:
            return image

        height, width = image.shape[:2]
        zooms = np.linspace(1.0, max_zoom, params["num_steps"])
        accum = np.zeros_like(image, dtype=np.float32)

        for z in zooms:
            if z == 1.0:
                accum += image
                continue
            crop_h = max(1, round(height / float(z)))
            crop_w = max(1, round(width / float(z)))
            top = (height - crop_h) // 2
            left = (width - crop_w) // 2
            cropped = image[top : top + crop_h, left : left + crop_w]
            resized = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)
            accum += resized.astype(np.float32)

        result: np.ndarray = np.clip(accum / np.float32(len(zooms)), 0.0, 1.0).astype(
            np.float32, copy=False
        )
        return result
