"""Gaussian additive noise corruption."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class GaussianNoise(BaseCorruption):
    """Additive zero-mean Gaussian noise calibrated by noise standard deviation."""

    name = "gaussian_noise"
    category = "noise"
    description = "Additive Gaussian noise on normalized [0, 1] pixel intensities."
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"std": 0.02, "mean": 0.0},
                calibration_note="Mild sensor noise (~34 dB theoretical peak SNR).",
                measurable_target="std=0.02 (~34.0 dB PSNR on unit peak)",
            ),
            2: SeveritySpec(
                level=2,
                params={"std": 0.05, "mean": 0.0},
                calibration_note="Light noise (~26 dB theoretical peak SNR).",
                measurable_target="std=0.05 (~26.0 dB PSNR on unit peak)",
            ),
            3: SeveritySpec(
                level=3,
                params={"std": 0.09, "mean": 0.0},
                calibration_note="Moderate noise (~20.9 dB theoretical peak SNR).",
                measurable_target="std=0.09 (~20.9 dB PSNR on unit peak)",
            ),
            4: SeveritySpec(
                level=4,
                params={"std": 0.15, "mean": 0.0},
                calibration_note="Strong noise (~16.5 dB theoretical peak SNR).",
                measurable_target="std=0.15 (~16.5 dB PSNR on unit peak)",
            ),
            5: SeveritySpec(
                level=5,
                params={"std": 0.24, "mean": 0.0},
                calibration_note="Severe noise (~12.4 dB theoretical peak SNR).",
                measurable_target="std=0.24 (~12.4 dB PSNR on unit peak)",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        std = float(params["std"])
        mean = float(params.get("mean", 0.0))
        if not np.isfinite(std) or std < 0.0 or std > 2.0:
            raise InvalidParameterError(f"std must be finite and in [0.0, 2.0], got {std}.")
        if not np.isfinite(mean) or abs(mean) > 1.0:
            raise InvalidParameterError(f"mean must be finite and in [-1.0, 1.0], got {mean}.")
        return {"std": std, "mean": mean}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        if params["std"] == 0.0 and params["mean"] == 0.0:
            return image
        noise = rng.normal(
            loc=params["mean"],
            scale=params["std"],
            size=image.shape,
        ).astype(np.float32)
        return np.clip(image + noise, 0.0, 1.0)
