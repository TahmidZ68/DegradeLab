"""Bit-depth reduction corruption with optional TPDF dithering."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class BitDepthReduction(BaseCorruption):
    """Quantizes pixel precision to ``bits`` per channel (``2**bits`` levels)."""

    name = "bit_depth_reduction"
    category = "digital"
    description = (
        "Simulates low bit-depth analog-to-digital quantization with optional dithering."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"bits": 6, "dither": False},
                calibration_note="6-bit per channel (64 levels).",
                measurable_target="bits=6",
            ),
            2: SeveritySpec(
                level=2,
                params={"bits": 5, "dither": False},
                calibration_note="5-bit per channel (32 levels).",
                measurable_target="bits=5",
            ),
            3: SeveritySpec(
                level=3,
                params={"bits": 4, "dither": False},
                calibration_note="4-bit per channel (16 levels).",
                measurable_target="bits=4",
            ),
            4: SeveritySpec(
                level=4,
                params={"bits": 3, "dither": False},
                calibration_note="3-bit per channel (8 levels).",
                measurable_target="bits=3",
            ),
            5: SeveritySpec(
                level=5,
                params={"bits": 2, "dither": False},
                calibration_note="2-bit per channel (4 levels).",
                measurable_target="bits=2",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        bits = params["bits"]
        dither = params.get("dither", False)
        if isinstance(bits, bool) or not isinstance(bits, int) or bits < 1 or bits > 8:
            raise InvalidParameterError(f"bits must be an integer in [1, 8], got {bits!r}.")
        if not isinstance(dither, bool):
            raise InvalidParameterError("dither must be a boolean.")
        return {"bits": bits, "dither": dither}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        levels = (1 << params["bits"]) - 1
        step = np.float32(1.0 / levels)
        working = image
        if params["dither"]:
            # Triangular PDF dither bounded to [-step, +step]
            u1 = rng.uniform(-0.5, 0.5, size=image.shape).astype(np.float32)
            u2 = rng.uniform(-0.5, 0.5, size=image.shape).astype(np.float32)
            working = np.clip(working + (u1 + u2) * step, 0.0, 1.0)
        quantized = np.round(working * np.float32(levels)) / np.float32(levels)
        result: np.ndarray = np.clip(quantized, 0.0, 1.0).astype(np.float32, copy=False)
        return result
