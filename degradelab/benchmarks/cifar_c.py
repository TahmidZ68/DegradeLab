"""Reference-compatible CIFAR-10-C / CIFAR-100-C corruptions (verified subset).

Implements verified corruption schedules from Dan Hendrycks & Thomas Dietterich
(ICLR 2019), ``hendrycks/robustness`` (``ImageNet-C/create_c/make_cifar_c.py``),
using ``schedule_type="benchmark_cifar_c"``.

Only schedules explicitly verified against ``make_cifar_c.py`` are included here;
other CIFAR-C corruptions remain unverified until their exact parameter tables
are audited.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import CorruptionRegistry

cifar_c_registry = CorruptionRegistry()

_REFERENCE = "Hendrycks & Dietterich (ICLR 2019), hendrycks/robustness make_cifar_c.py"


@cifar_c_registry.register
class CifarCGaussianNoise(BaseCorruption):
    """CIFAR-10-C / CIFAR-100-C ``gaussian_noise`` (c = [0.04, 0.06, 0.08, 0.09, 0.10])."""

    name = "gaussian_noise"
    category = "noise"
    description = "CIFAR-10-C / CIFAR-100-C reference additive Gaussian noise."
    schedule_type = "benchmark_cifar_c"
    reference = _REFERENCE

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        scales = (0.04, 0.06, 0.08, 0.09, 0.10)
        return {
            lvl: SeveritySpec(
                level=lvl,
                params={"std": val},
                calibration_note=f"Official CIFAR-C gaussian_noise c[{lvl - 1}]={val}.",
                measurable_target=f"std={val}",
            )
            for lvl, val in enumerate(scales, start=1)
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        std = float(params["std"])
        if not np.isfinite(std) or std < 0.0:
            raise InvalidParameterError(f"std must be non-negative and finite, got {std}.")
        return {"std": std}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        noise = rng.normal(loc=0.0, scale=params["std"], size=image.shape).astype(np.float32)
        out: np.ndarray = np.clip(image + noise, 0.0, 1.0).astype(np.float32, copy=False)
        return out


@cifar_c_registry.register
class CifarCPixelate(BaseCorruption):
    """CIFAR-10-C / CIFAR-100-C reference ``pixelate`` (c = [0.95, 0.90, 0.85, 0.75, 0.65])."""

    name = "pixelate"
    category = "digital"
    description = "CIFAR-10-C / CIFAR-100-C reference PIL BOX-filter pixelation."
    schedule_type = "benchmark_cifar_c"
    reference = _REFERENCE

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        scales = (0.95, 0.90, 0.85, 0.75, 0.65)
        return {
            lvl: SeveritySpec(
                level=lvl,
                params={"scale": val},
                calibration_note=f"Official CIFAR-C pixelate c[{lvl - 1}]={val} (PIL BOX).",
                measurable_target=f"scale={val}",
            )
            for lvl, val in enumerate(scales, start=1)
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        scale = float(params["scale"])
        if not np.isfinite(scale) or scale <= 0.0 or scale > 1.0:
            raise InvalidParameterError(f"scale must be in (0.0, 1.0], got {scale}.")
        return {"scale": scale}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng
        height, width = image.shape[:2]
        uint8_img = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
        pil_mode = "L" if uint8_img.ndim == 2 else "RGB"
        pil_img = Image.fromarray(uint8_img, mode=pil_mode)
        small_w = max(1, int(width * params["scale"]))
        small_h = max(1, int(height * params["scale"]))
        down = pil_img.resize((small_w, small_h), Image.Resampling.BOX)
        up = down.resize((width, height), Image.Resampling.BOX)
        arr = np.asarray(up, dtype=np.float32) / 255.0
        out: np.ndarray = np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)
        return out
