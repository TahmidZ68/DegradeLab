"""Highlight overexposure and bloom saturation corruption."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class Overexposure(BaseCorruption):
    """Simulates sensor overexposure with highlight clipping and soft bloom bleed."""

    name = "overexposure"
    category = "lighting"
    description = "Simulates sensor saturation and highlight blooming from excess exposure."
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"gain": 1.25, "bloom_strength": 0.10},
                calibration_note="Mild overexposure (+0.32 EV equivalent gain).",
                measurable_target="gain=1.25, bloom_strength=0.10",
            ),
            2: SeveritySpec(
                level=2,
                params={"gain": 1.55, "bloom_strength": 0.18},
                calibration_note="Noticeable highlight clipping (+0.63 EV gain).",
                measurable_target="gain=1.55, bloom_strength=0.18",
            ),
            3: SeveritySpec(
                level=3,
                params={"gain": 1.90, "bloom_strength": 0.28},
                calibration_note="Moderate overexposure with soft bloom (+0.93 EV gain).",
                measurable_target="gain=1.90, bloom_strength=0.28",
            ),
            4: SeveritySpec(
                level=4,
                params={"gain": 2.35, "bloom_strength": 0.38},
                calibration_note="Strong saturation washing out bright regions.",
                measurable_target="gain=2.35, bloom_strength=0.38",
            ),
            5: SeveritySpec(
                level=5,
                params={"gain": 2.90, "bloom_strength": 0.50},
                calibration_note="Severe blowout saturating midtones and highlights.",
                measurable_target="gain=2.90, bloom_strength=0.50",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        gain = float(params["gain"])
        bloom = float(params.get("bloom_strength", 0.2))
        if not np.isfinite(gain) or gain < 1.0 or gain > 10.0:
            raise InvalidParameterError(f"gain must be finite and in [1.0, 10.0], got {gain}.")
        if not np.isfinite(bloom) or bloom < 0.0 or bloom > 1.0:
            raise InvalidParameterError(
                f"bloom_strength must be finite and in [0.0, 1.0], got {bloom}."
            )
        return {"gain": gain, "bloom_strength": bloom}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng  # Deterministic gain + bloom
        amplified = image * np.float32(params["gain"])
        excess = np.maximum(amplified - np.float32(1.0), np.float32(0.0))
        bloom_strength = params["bloom_strength"]
        if bloom_strength > 0.0 and float(np.max(excess)) > 0.0:
            sigma = max(1.0, min(image.shape[:2]) * 0.04)
            glow = cv2.GaussianBlur(
                excess,
                ksize=(0, 0),
                sigmaX=sigma,
                sigmaY=sigma,
                borderType=cv2.BORDER_REFLECT_101,
            )
            amplified = amplified + glow.astype(np.float32) * np.float32(bloom_strength)
        result: np.ndarray = np.clip(amplified, 0.0, 1.0).astype(np.float32, copy=False)
        return result
