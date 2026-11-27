"""Randomized rectangular occlusion corruption."""

from __future__ import annotations

from typing import Any

import numpy as np

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import register_corruption


@register_corruption
class RandomOcclusion(BaseCorruption):
    """Occludes one or more rectangular image regions to simulate partial obstruction."""

    name = "random_occlusion"
    category = "spatial"
    description = (
        "Places deterministic randomized rectangular occlusion patches over the image."
    )
    schedule_type = "degradelab"
    supports_grayscale = True
    supports_rgb = True
    reference = (
        "Cutout / Random Erasing occlusion concept (DeVries & Taylor 2017; Zhong et al. 2020)"
    )

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            1: SeveritySpec(
                level=1,
                params={"num_patches": 1, "area_fraction": 0.04, "fill_mode": "black"},
                calibration_note="1 small patch occluding ~4% of image area.",
                measurable_target="num_patches=1, area_fraction=0.04",
            ),
            2: SeveritySpec(
                level=2,
                params={"num_patches": 1, "area_fraction": 0.09, "fill_mode": "black"},
                calibration_note="1 patch occluding ~9% of image area.",
                measurable_target="num_patches=1, area_fraction=0.09",
            ),
            3: SeveritySpec(
                level=3,
                params={"num_patches": 2, "area_fraction": 0.08, "fill_mode": "black"},
                calibration_note="2 patches occluding ~8% area each (~16% total).",
                measurable_target="num_patches=2, area_fraction=0.08",
            ),
            4: SeveritySpec(
                level=4,
                params={"num_patches": 2, "area_fraction": 0.14, "fill_mode": "black"},
                calibration_note="2 larger patches occluding ~14% area each.",
                measurable_target="num_patches=2, area_fraction=0.14",
            ),
            5: SeveritySpec(
                level=5,
                params={"num_patches": 3, "area_fraction": 0.16, "fill_mode": "black"},
                calibration_note="3 large patches occluding substantial object context.",
                measurable_target="num_patches=3, area_fraction=0.16",
            ),
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        num_patches = params["num_patches"]
        area_frac = float(params["area_fraction"])
        fill_mode = str(params.get("fill_mode", "black")).lower()
        if (
            isinstance(num_patches, bool)
            or not isinstance(num_patches, int)
            or num_patches < 0
            or num_patches > 50
        ):
            raise InvalidParameterError(
                f"num_patches must be an integer in [0, 50], got {num_patches!r}."
            )
        if not np.isfinite(area_frac) or area_frac < 0.0 or area_frac > 0.9:
            raise InvalidParameterError(
                f"area_fraction must be finite and in [0.0, 0.9], got {area_frac}."
            )
        if fill_mode not in ("black", "mean", "random", "noise"):
            raise InvalidParameterError(
                f"fill_mode must be 'black', 'mean', 'random', or 'noise', got {fill_mode!r}."
            )
        return {
            "num_patches": num_patches,
            "area_fraction": area_frac,
            "fill_mode": fill_mode,
        }

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        if params["num_patches"] == 0 or params["area_fraction"] == 0.0:
            return image

        height, width = image.shape[:2]
        out = image.copy()
        target_area = height * width * params["area_fraction"]
        fill_mode = params["fill_mode"]
        mean_val = np.mean(image, axis=(0, 1), keepdims=True, dtype=np.float32)

        for _ in range(params["num_patches"]):
            aspect = float(rng.uniform(0.5, 2.0))
            patch_h = max(1, min(height, round(np.sqrt(target_area * aspect))))
            patch_w = max(1, min(width, round(np.sqrt(target_area / aspect))))
            top = int(rng.integers(0, max(1, height - patch_h + 1)))
            left = int(rng.integers(0, max(1, width - patch_w + 1)))

            if fill_mode == "black":
                out[top : top + patch_h, left : left + patch_w] = 0.0
            elif fill_mode == "mean":
                out[top : top + patch_h, left : left + patch_w] = mean_val
            elif fill_mode == "random":
                color_shape = (1, 1, image.shape[2]) if image.ndim == 3 else (1, 1)
                out[top : top + patch_h, left : left + patch_w] = rng.uniform(
                    0.0, 1.0, size=color_shape
                ).astype(np.float32)
            else:
                patch_shape = (
                    (patch_h, patch_w, image.shape[2])
                    if image.ndim == 3
                    else (patch_h, patch_w)
                )
                out[top : top + patch_h, left : left + patch_w] = rng.uniform(
                    0.0, 1.0, size=patch_shape
                ).astype(np.float32)

        return out
