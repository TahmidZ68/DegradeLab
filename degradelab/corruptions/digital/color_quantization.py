"""Adaptive palette color quantization corruption."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class ColorQuantization(BaseCorruption):
    """Reduces image color palette size using deterministic median-cut quantization."""

    name = "color_quantization"
    category = "digital"
    description = (
        "Reduces the number of distinct palette colors via median-cut quantization "
        "(or uniform level quantization for grayscale)."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"num_colors": 64},
                calibration_note="64-color palette (subtle banding in smooth gradients).",
                measurable_target="num_colors=64",
            ),
            2: SeveritySpec(
                level=2,
                params={"num_colors": 32},
                calibration_note="32-color palette (noticeable color stepping).",
                measurable_target="num_colors=32",
            ),
            3: SeveritySpec(
                level=3,
                params={"num_colors": 16},
                calibration_note="16-color palette.",
                measurable_target="num_colors=16",
            ),
            4: SeveritySpec(
                level=4,
                params={"num_colors": 8},
                calibration_note="8-color palette (strong contour banding).",
                measurable_target="num_colors=8",
            ),
            5: SeveritySpec(
                level=5,
                params={"num_colors": 4},
                calibration_note="4-color palette (extreme palette compression).",
                measurable_target="num_colors=4",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        num_colors = params["num_colors"]
        if (
            isinstance(num_colors, bool)
            or not isinstance(num_colors, int)
            or num_colors < 2
            or num_colors > 256
        ):
            raise InvalidParameterError(
                f"num_colors must be an integer in [2, 256], got {num_colors!r}."
            )
        return {"num_colors": num_colors}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng  # Deterministic median-cut quantization
        n = params["num_colors"]
        if image.ndim == 2:
            steps = float(n - 1)
            quantized = np.round(image * steps) / steps
            result_g: np.ndarray = np.clip(quantized, 0.0, 1.0).astype(np.float32, copy=False)
            return result_g

        uint8_img = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
        pil_img = Image.fromarray(uint8_img, mode="RGB")
        paletted = pil_img.quantize(
            colors=n,
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.NONE,
        )
        restored = np.asarray(paletted.convert("RGB"), dtype=np.float32) / 255.0
        result: np.ndarray = np.clip(restored, 0.0, 1.0).astype(np.float32, copy=False)
        return result
