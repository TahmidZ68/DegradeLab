"""Poisson (photon shot) noise corruption."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class PoissonNoise(BaseCorruption):
    """Signal-dependent Poisson photon-counting (shot) noise."""

    name = "poisson_noise"
    category = "noise"
    description = "Signal-dependent Poisson noise parameterized by peak photon count."
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"peak_photons": 250.0},
                calibration_note="High photon count; subtle shot noise (std ~ 1/sqrt(250)).",
                measurable_target="peak_photons=250",
            ),
            2: SeveritySpec(
                level=2,
                params={"peak_photons": 100.0},
                calibration_note="Moderate-high photon count (std ~ 0.10 at peak).",
                measurable_target="peak_photons=100",
            ),
            3: SeveritySpec(
                level=3,
                params={"peak_photons": 45.0},
                calibration_note="Moderate low-photon regime (std ~ 0.15 at peak).",
                measurable_target="peak_photons=45",
            ),
            4: SeveritySpec(
                level=4,
                params={"peak_photons": 20.0},
                calibration_note="Low-photon regime (std ~ 0.22 at peak).",
                measurable_target="peak_photons=20",
            ),
            5: SeveritySpec(
                level=5,
                params={"peak_photons": 8.0},
                calibration_note="Very low-photon regime; heavy shot noise (std ~ 0.35 at peak).",
                measurable_target="peak_photons=8",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        peak = float(params["peak_photons"])
        if not np.isfinite(peak) or peak <= 0.0 or peak > 1e6:
            raise InvalidParameterError(
                f"peak_photons must be finite and in (0, 1e6], got {peak}."
            )
        return {"peak_photons": peak}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        peak = params["peak_photons"]
        lam = np.maximum(image, 0.0) * peak
        sampled = rng.poisson(lam).astype(np.float32) / np.float32(peak)
        result: np.ndarray = np.clip(sampled, 0.0, 1.0).astype(np.float32, copy=False)
        return result
