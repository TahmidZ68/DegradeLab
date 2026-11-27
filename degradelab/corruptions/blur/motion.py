"""Linear motion blur corruption."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


def _build_motion_kernel(kernel_size: int, angle_deg: float) -> np.ndarray:
    """Create a normalized 2D linear motion PSF kernel rotated by ``angle_deg``."""
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = (kernel_size - 1) / 2.0
    kernel[round(center), :] = 1.0
    rot_matrix = cv2.getRotationMatrix2D((center, center), angle_deg, 1.0)
    rotated = cv2.warpAffine(
        kernel,
        rot_matrix,
        (kernel_size, kernel_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    total = float(rotated.sum())
    if total <= 0.0:
        rotated[round(center), round(center)] = 1.0
        total = 1.0
    return (rotated / total).astype(np.float32)


@register_corruption
class MotionBlur(BaseCorruption):
    """Directional linear motion blur simulating camera or subject movement."""

    name = "motion_blur"
    category = "blur"
    description = "Linear motion blur kernel with configurable length and angle."
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"kernel_size": 5, "angle": None},
                calibration_note="Minor camera shake (5 px linear streak).",
                measurable_target="kernel_size=5 px",
            ),
            2: SeveritySpec(
                level=2,
                params={"kernel_size": 9, "angle": None},
                calibration_note="Light motion blur (9 px linear streak).",
                measurable_target="kernel_size=9 px",
            ),
            3: SeveritySpec(
                level=3,
                params={"kernel_size": 15, "angle": None},
                calibration_note="Moderate motion blur (15 px linear streak).",
                measurable_target="kernel_size=15 px",
            ),
            4: SeveritySpec(
                level=4,
                params={"kernel_size": 23, "angle": None},
                calibration_note="Strong motion blur (23 px linear streak).",
                measurable_target="kernel_size=23 px",
            ),
            5: SeveritySpec(
                level=5,
                params={"kernel_size": 35, "angle": None},
                calibration_note="Severe motion smear (35 px linear streak).",
                measurable_target="kernel_size=35 px",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        raw_size = params["kernel_size"]
        if isinstance(raw_size, bool) or not isinstance(raw_size, int):
            raise InvalidParameterError(
                f"kernel_size must be an integer, got {type(raw_size).__name__}."
            )
        if raw_size < 3 or raw_size > 151 or raw_size % 2 == 0:
            raise InvalidParameterError(
                f"kernel_size must be an odd integer in [3, 151], got {raw_size}."
            )
        angle = params.get("angle")
        if angle is not None:
            angle = float(angle)
            if not np.isfinite(angle):
                raise InvalidParameterError(f"angle must be finite, got {angle}.")
            angle = angle % 360.0
        return {"kernel_size": raw_size, "angle": angle}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        angle = (
            float(rng.uniform(0.0, 360.0))
            if params["angle"] is None
            else float(params["angle"])
        )
        kernel = _build_motion_kernel(params["kernel_size"], angle)
        blurred = cv2.filter2D(
            image,
            ddepth=-1,
            kernel=kernel,
            borderType=cv2.BORDER_REFLECT_101,
        )
        return np.clip(blurred.astype(np.float32), 0.0, 1.0)
