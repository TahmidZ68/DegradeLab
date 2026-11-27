"""Spatial block pixelation corruption."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class Pixelation(BaseCorruption):
    """Spatial block pixelation via area downsampling and nearest-neighbor reconstruction."""

    name = "pixelation"
    category = "digital"
    description = (
        "Produces blocky mosaic pixelation by downsampling by block_size and upsampling "
        "with nearest-neighbor interpolation."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"block_size": 2},
                calibration_note="2x2 pixel mosaic blocks.",
                measurable_target="block_size=2 px",
            ),
            2: SeveritySpec(
                level=2,
                params={"block_size": 4},
                calibration_note="4x4 pixel mosaic blocks.",
                measurable_target="block_size=4 px",
            ),
            3: SeveritySpec(
                level=3,
                params={"block_size": 6},
                calibration_note="6x6 pixel mosaic blocks.",
                measurable_target="block_size=6 px",
            ),
            4: SeveritySpec(
                level=4,
                params={"block_size": 8},
                calibration_note="8x8 pixel mosaic blocks.",
                measurable_target="block_size=8 px",
            ),
            5: SeveritySpec(
                level=5,
                params={"block_size": 12},
                calibration_note="12x12 coarse mosaic pixelation.",
                measurable_target="block_size=12 px",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        block = params["block_size"]
        if isinstance(block, bool) or not isinstance(block, int) or block < 1 or block > 128:
            raise InvalidParameterError(
                f"block_size must be an integer in [1, 128], got {block!r}."
            )
        return {"block_size": block}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng  # Deterministic mosaic
        block = params["block_size"]
        if block == 1:
            return image

        height, width = image.shape[:2]
        small_w = max(1, width // block)
        small_h = max(1, height // block)
        down = cv2.resize(image, (small_w, small_h), interpolation=cv2.INTER_AREA)
        up = cv2.resize(down, (width, height), interpolation=cv2.INTER_NEAREST)
        result: np.ndarray = np.clip(up.astype(np.float32), 0.0, 1.0).astype(
            np.float32, copy=False
        )
        return result
