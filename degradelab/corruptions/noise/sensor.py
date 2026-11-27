"""Composite CMOS/CCD camera sensor noise approximation."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class SensorNoise(BaseCorruption):
    """Approximate camera sensor noise combining shot, read, and column fixed-pattern noise."""

    name = "sensor_noise"
    category = "noise"
    description = (
        "Composite sensor noise approximation combining Poisson shot noise, Gaussian "
        "readout noise, and column fixed-pattern noise."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True
    reference = "Poisson-Gaussian heteroscedastic + FPN sensor approximation (Foi et al. 2008)"

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"peak_photons": 220.0, "read_std": 0.010, "fpn_std": 0.003},
                calibration_note="Low-gain sensor noise (high SNR).",
                measurable_target="peak_photons=220, read_std=0.010, fpn_std=0.003",
            ),
            2: SeveritySpec(
                level=2,
                params={"peak_photons": 110.0, "read_std": 0.022, "fpn_std": 0.006},
                calibration_note="Moderate indoor gain sensor noise.",
                measurable_target="peak_photons=110, read_std=0.022, fpn_std=0.006",
            ),
            3: SeveritySpec(
                level=3,
                params={"peak_photons": 55.0, "read_std": 0.040, "fpn_std": 0.010},
                calibration_note="Elevated-ISO sensor noise with faint column banding.",
                measurable_target="peak_photons=55, read_std=0.040, fpn_std=0.010",
            ),
            4: SeveritySpec(
                level=4,
                params={"peak_photons": 26.0, "read_std": 0.065, "fpn_std": 0.016},
                calibration_note="High-ISO low-light sensor noise.",
                measurable_target="peak_photons=26, read_std=0.065, fpn_std=0.016",
            ),
            5: SeveritySpec(
                level=5,
                params={"peak_photons": 12.0, "read_std": 0.100, "fpn_std": 0.024},
                calibration_note="Extreme gain sensor noise with pronounced read & FPN artifacts.",
                measurable_target="peak_photons=12, read_std=0.100, fpn_std=0.024",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        peak = float(params["peak_photons"])
        read_std = float(params["read_std"])
        fpn_std = float(params.get("fpn_std", 0.0))
        if not np.isfinite(peak) or peak <= 0.0 or peak > 1e6:
            raise InvalidParameterError(f"peak_photons must be in (0, 1e6], got {peak}.")
        if not np.isfinite(read_std) or read_std < 0.0 or read_std > 1.0:
            raise InvalidParameterError(f"read_std must be in [0.0, 1.0], got {read_std}.")
        if not np.isfinite(fpn_std) or fpn_std < 0.0 or fpn_std > 0.5:
            raise InvalidParameterError(f"fpn_std must be in [0.0, 0.5], got {fpn_std}.")
        return {"peak_photons": peak, "read_std": read_std, "fpn_std": fpn_std}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        peak = params["peak_photons"]
        shot = rng.poisson(np.maximum(image, 0.0) * peak).astype(np.float32) / np.float32(peak)
        read = (
            rng.normal(0.0, params["read_std"], size=image.shape).astype(np.float32)
            if params["read_std"] > 0.0
            else np.float32(0.0)
        )
        width = image.shape[1]
        fpn: np.ndarray | np.float32
        if params["fpn_std"] > 0.0:
            col_shape = (1, width, image.shape[2]) if image.ndim == 3 else (1, width)
            fpn = rng.normal(0.0, params["fpn_std"], size=col_shape).astype(np.float32)
        else:
            fpn = np.float32(0.0)
        result: np.ndarray = np.clip(shot + read + fpn, 0.0, 1.0).astype(np.float32, copy=False)
        return result
