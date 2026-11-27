"""JPEG lossy compression artifact corruption."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class JpegCompression(BaseCorruption):
    """Lossy JPEG encoding/decoding producing DCT blocking and chroma ringing."""

    name = "jpeg_compression"
    category = "digital"
    description = "In-memory JPEG encode/decode at controlled quality levels."
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"quality": 75},
                calibration_note="Standard web JPEG compression (quality=75).",
                measurable_target="JPEG quality=75",
            ),
            2: SeveritySpec(
                level=2,
                params={"quality": 55},
                calibration_note="Noticeable compression with mild ringing (quality=55).",
                measurable_target="JPEG quality=55",
            ),
            3: SeveritySpec(
                level=3,
                params={"quality": 35},
                calibration_note="Moderate 8x8 DCT blocking artifacts (quality=35).",
                measurable_target="JPEG quality=35",
            ),
            4: SeveritySpec(
                level=4,
                params={"quality": 20},
                calibration_note="Strong blocking and chroma subsampling loss (quality=20).",
                measurable_target="JPEG quality=20",
            ),
            5: SeveritySpec(
                level=5,
                params={"quality": 10},
                calibration_note="Severe JPEG degradation and heavy quantization (quality=10).",
                measurable_target="JPEG quality=10",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        quality = params["quality"]
        if isinstance(quality, bool) or not isinstance(quality, int):
            raise InvalidParameterError(
                f"quality must be an integer in [1, 100], got {type(quality).__name__}."
            )
        if quality < 1 or quality > 100:
            raise InvalidParameterError(f"quality must be in [1, 100], got {quality}.")
        return {"quality": quality}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng  # Deterministic codec roundtrip
        uint8_img = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
        pil_mode = "L" if uint8_img.ndim == 2 else "RGB"
        pil_img = Image.fromarray(uint8_img, mode=pil_mode)

        buffer = BytesIO()
        pil_img.save(buffer, format="JPEG", quality=params["quality"])
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            arr = np.asarray(decoded.convert(pil_mode), dtype=np.float32) / 255.0
        result: np.ndarray = np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)
        return result
