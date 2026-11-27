"""Contrast reduction corruption."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class Contrast(BaseCorruption):
    """Linear contrast scaling around image mean or mid-gray pivot."""

    name = "contrast"
    category = "lighting"
    description = (
        "Reduces or scales dynamic contrast around the mean intensity or 0.5 pivot."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True
    reference = "Linear contrast scaling (Hendrycks & Dietterich 2019 concept; DegradeLab schedule)"

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"factor": 0.80, "pivot_mode": "mean"},
                calibration_note="80% contrast retained.",
                measurable_target="factor=0.80",
            ),
            2: SeveritySpec(
                level=2,
                params={"factor": 0.65, "pivot_mode": "mean"},
                calibration_note="65% contrast retained.",
                measurable_target="factor=0.65",
            ),
            3: SeveritySpec(
                level=3,
                params={"factor": 0.50, "pivot_mode": "mean"},
                calibration_note="50% contrast retained.",
                measurable_target="factor=0.50",
            ),
            4: SeveritySpec(
                level=4,
                params={"factor": 0.35, "pivot_mode": "mean"},
                calibration_note="35% contrast retained.",
                measurable_target="factor=0.35",
            ),
            5: SeveritySpec(
                level=5,
                params={"factor": 0.20, "pivot_mode": "mean"},
                calibration_note="20% contrast retained (severely washed-out image).",
                measurable_target="factor=0.20",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        factor = float(params["factor"])
        pivot_mode = str(params.get("pivot_mode", "mean")).lower()
        if not np.isfinite(factor) or factor < 0.0 or factor > 3.0:
            raise InvalidParameterError(
                f"factor must be finite and in [0.0, 3.0], got {factor}."
            )
        if pivot_mode not in ("mean", "midpoint"):
            raise InvalidParameterError(
                f"pivot_mode must be 'mean' or 'midpoint', got {pivot_mode!r}."
            )
        return {"factor": factor, "pivot_mode": pivot_mode}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng  # Deterministic contrast transform
        pivot = (
            np.mean(image, axis=(0, 1), keepdims=True, dtype=np.float32)
            if params["pivot_mode"] == "mean"
            else np.float32(0.5)
        )
        scaled = (image - pivot) * np.float32(params["factor"]) + pivot
        result: np.ndarray = np.clip(scaled, 0.0, 1.0).astype(np.float32, copy=False)
        return result
