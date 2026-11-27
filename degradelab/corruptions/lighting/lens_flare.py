"""Synthetic optical lens flare and veiling glare approximation."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class LensFlare(BaseCorruption):
    """Synthetic approximation of optical lens flare, starburst glow, and aperture ghosts."""

    name = "lens_flare"
    category = "lighting"
    description = (
        "Controlled synthetic approximation of optical lens flare using veiling glare, "
        "radial starburst, and secondary ghost discs."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"intensity": 0.20, "num_ghosts": 2},
                calibration_note="Subtle peripheral glare and faint ghosting.",
                measurable_target="intensity=0.20, num_ghosts=2",
            ),
            2: SeveritySpec(
                level=2,
                params={"intensity": 0.35, "num_ghosts": 3},
                calibration_note="Mild lens flare reducing local contrast near light source.",
                measurable_target="intensity=0.35, num_ghosts=3",
            ),
            3: SeveritySpec(
                level=3,
                params={"intensity": 0.50, "num_ghosts": 4},
                calibration_note="Moderate glare bloom and visible aperture ghosts.",
                measurable_target="intensity=0.50, num_ghosts=4",
            ),
            4: SeveritySpec(
                level=4,
                params={"intensity": 0.68, "num_ghosts": 5},
                calibration_note="Strong lens flare washing out nearby structures.",
                measurable_target="intensity=0.68, num_ghosts=5",
            ),
            5: SeveritySpec(
                level=5,
                params={"intensity": 0.85, "num_ghosts": 6},
                calibration_note="Severe veiling glare and prominent multi-ghost flare.",
                measurable_target="intensity=0.85, num_ghosts=6",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        intensity = float(params["intensity"])
        num_ghosts = params.get("num_ghosts", 3)
        if not np.isfinite(intensity) or intensity < 0.0 or intensity > 1.0:
            raise InvalidParameterError(
                f"intensity must be finite and in [0.0, 1.0], got {intensity}."
            )
        if isinstance(num_ghosts, bool) or not isinstance(num_ghosts, int) or num_ghosts < 0:
            raise InvalidParameterError("num_ghosts must be a non-negative integer.")
        return {"intensity": intensity, "num_ghosts": num_ghosts}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        intensity = params["intensity"]
        if intensity == 0.0:
            return image

        height, width = image.shape[:2]
        yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

        # Place primary flare source near upper/edge quadrants
        src_x = float(rng.uniform(0.10, 0.90))
        src_y = float(rng.uniform(0.08, 0.45))

        dx = xx - np.float32(src_x)
        dy = yy - np.float32(src_y)
        dist = np.sqrt(dx * dx + dy * dy)
        theta = np.arctan2(dy, dx)

        # Primary Gaussian glow + 6-ray aperture starburst
        glow = np.exp(-(dist**2) / np.float32(0.06)).astype(np.float32)
        rays = (0.5 + 0.5 * np.cos(6.0 * theta)) ** 4
        starburst = (rays * np.exp(-dist / np.float32(0.28))).astype(np.float32)
        flare_2d = np.clip(0.75 * glow + 0.45 * starburst, 0.0, 1.2).astype(np.float32)

        if image.ndim == 3:
            flare = np.stack(
                [flare_2d * 1.0, flare_2d * 0.96, flare_2d * 0.86],
                axis=2,
            )
        else:
            flare = flare_2d

        # Add secondary aperture ghost discs along the optical axis through (0.5, 0.5)
        axis_dx = 0.5 - src_x
        axis_dy = 0.5 - src_y
        for _ in range(params["num_ghosts"]):
            t = float(rng.uniform(0.35, 1.85))
            gx = src_x + t * axis_dx
            gy = src_y + t * axis_dy
            radius = float(rng.uniform(0.04, 0.12))
            g_dist = np.sqrt((xx - np.float32(gx)) ** 2 + (yy - np.float32(gy)) ** 2)
            disc = np.clip(1.0 - (g_dist / np.float32(radius)) ** 2, 0.0, 1.0) * 0.35
            if image.ndim == 3:
                tint = rng.uniform(0.65, 1.0, size=(1, 1, 3)).astype(np.float32)
                flare += disc[:, :, np.newaxis] * tint
            else:
                flare += disc

        flare_scaled = np.clip(flare * np.float32(intensity), 0.0, 1.0)
        # Screen blend keeps highlights natural without negative values
        combined = image + flare_scaled * (np.float32(1.0) - image)
        result: np.ndarray = np.clip(combined, 0.0, 1.0).astype(np.float32, copy=False)
        return result
