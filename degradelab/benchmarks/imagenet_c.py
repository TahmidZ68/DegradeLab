"""Reference-compatible ImageNet-C corruptions and baseline error tables.

Implements ImageNet-C corruptions matching Dan Hendrycks & Thomas Dietterich (ICLR 2019),
``hendrycks/robustness`` (``ImageNet-C/imagenet_c/imagenet_c/corruptions.py``), with
isolated ``numpy.random.Generator`` seeds and ``schedule_type="benchmark_imagenet_c"``.

Coverage Note:
    Hendrycks & Dietterich (2019) define **15 primary evaluation corruptions**
    (``IMAGENET_C_PRIMARY_CORRUPTIONS``) and **4 additional validation corruptions**
    (``IMAGENET_C_VALIDATION_CORRUPTIONS``: ``speckle_noise``, ``gaussian_blur``,
    ``spatter``, and ``saturate``).

    ``imagenet_c_registry`` currently provides **10 entries**:
    - **9 of the 15 primary evaluation corruptions**: ``gaussian_noise``, ``shot_noise``,
      ``impulse_noise``, ``defocus_blur``, ``zoom_blur``, ``brightness``, ``contrast``,
      ``pixelate``, and ``jpeg_compression``.
    - **1 validation corruption**: ``speckle_noise`` (held-out ImageNet-C validation set;
      not one of the 15 primary evaluation corruptions).

    The remaining 6 primary corruptions (``glass_blur``, ``motion_blur``, ``snow``,
    ``frost``, ``fog``, ``elastic_transform``) and 3 validation corruptions
    (``gaussian_blur``, ``spatter``, ``saturate``) are intentionally excluded rather than
    claiming unverified parity across ImageMagick/``wand``, external assets, or bugs in
    upstream constants.
"""

from __future__ import annotations

from io import BytesIO
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import zoom as scizoom

from degradelab.core.base import BaseCorruption, InvalidParameterError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import CorruptionRegistry

imagenet_c_registry = CorruptionRegistry()

IMAGENET_C_PRIMARY_CORRUPTIONS: tuple[str, ...] = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
)

IMAGENET_C_VALIDATION_CORRUPTIONS: tuple[str, ...] = (
    "speckle_noise",
    "gaussian_blur",
    "spatter",
    "saturate",
)

# Official Hendrycks & Dietterich (2019) ImageNet-C AlexNet aggregate top-1 error rates
# across severities 1..5 for the 15 primary evaluation corruptions only.
IMAGENET_C_ALEXNET_MEAN_ERRORS: dict[str, float] = {
    "gaussian_noise": 0.886,
    "shot_noise": 0.894,
    "impulse_noise": 0.923,
    "defocus_blur": 0.820,
    "glass_blur": 0.826,
    "motion_blur": 0.786,
    "zoom_blur": 0.798,
    "snow": 0.867,
    "frost": 0.827,
    "fog": 0.819,
    "brightness": 0.565,
    "contrast": 0.853,
    "elastic_transform": 0.646,
    "pixelate": 0.718,
    "jpeg_compression": 0.607,
}
IMAGENET_C_ALEXNET_CLEAN_ERROR: float = 0.4355

_REFERENCE = "Hendrycks & Dietterich (ICLR 2019), hendrycks/robustness ImageNet-C corruptions.py"


def _rgb_to_hsv_unit(rgb: np.ndarray) -> np.ndarray:
    """Convert float32 RGB in [0, 1] to HSV in [0, 1] matching skimage.color.rgb2hsv."""
    arr = np.asarray(rgb, dtype=np.float64)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    v = maxc
    delta = maxc - minc

    s = np.divide(delta, maxc, out=np.zeros_like(maxc), where=maxc > 0.0)
    h = np.zeros_like(maxc)
    nz = delta > 0.0

    mask_r = nz & (maxc == r)
    mask_g = nz & (maxc == g) & ~mask_r
    mask_b = nz & ~mask_r & ~mask_g

    h[mask_r] = ((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0
    h[mask_g] = ((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0
    h[mask_b] = ((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0
    h = (h / 6.0) % 1.0
    return np.stack([h, s, v], axis=2)


def _hsv_to_rgb_unit(hsv: np.ndarray) -> np.ndarray:
    """Convert float64 HSV in [0, 1] back to float32 RGB in [0, 1]."""
    h = hsv[:, :, 0] * 6.0
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    i = np.floor(h).astype(np.int64) % 6
    f = h - np.floor(h)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    r = np.empty_like(v)
    g = np.empty_like(v)
    b = np.empty_like(v)

    for sector, (rv, gv, bv) in enumerate(
        ((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))
    ):
        mask = i == sector
        r[mask] = rv[mask]
        g[mask] = gv[mask]
        b[mask] = bv[mask]

    out: np.ndarray = np.clip(np.stack([r, g, b], axis=2), 0.0, 1.0).astype(np.float32)
    return out


def _imagenet_c_disk(radius: float, alias_blur: float) -> np.ndarray:
    """Exact ``disk(radius, alias_blur)`` kernel from ImageNet-C ``corruptions.py``."""
    if radius <= 8:
        coords = np.arange(-8, 8 + 1)
        ksize = (3, 3)
    else:
        r_int = int(radius)
        coords = np.arange(-r_int, r_int + 1)
        ksize = (5, 5)
    xx, yy = np.meshgrid(coords, coords)
    aliased_disk = np.array((xx**2 + yy**2) <= radius**2, dtype=np.float32)
    aliased_disk /= np.sum(aliased_disk)
    blurred: np.ndarray = cv2.GaussianBlur(aliased_disk, ksize=ksize, sigmaX=alias_blur)
    return blurred.astype(np.float32)


def _imagenet_c_clipped_zoom(img: np.ndarray, zoom_factor: float) -> np.ndarray:
    """Exact ``clipped_zoom`` helper from ImageNet-C ``corruptions.py``."""
    height = img.shape[0]
    crop_h = int(np.ceil(height / float(zoom_factor)))
    top = (height - crop_h) // 2
    cropped = img[top : top + crop_h, top : top + crop_h]
    factors = (zoom_factor, zoom_factor, 1) if img.ndim == 3 else (zoom_factor, zoom_factor)
    zoomed = scizoom(cropped, factors, order=1)
    trim_top = (zoomed.shape[0] - height) // 2
    out: np.ndarray = zoomed[trim_top : trim_top + height, trim_top : trim_top + height]
    return out.astype(np.float32)


@imagenet_c_registry.register
class ImageNetCGaussianNoise(BaseCorruption):
    """ImageNet-C reference ``gaussian_noise`` (c = [0.08, 0.12, 0.18, 0.26, 0.38])."""

    name = "gaussian_noise"
    category = "noise"
    description = "ImageNet-C reference additive Gaussian noise."
    schedule_type = "benchmark_imagenet_c"
    reference = _REFERENCE

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        scales = (0.08, 0.12, 0.18, 0.26, 0.38)
        return {
            lvl: SeveritySpec(
                level=lvl,
                params={"std": val},
                calibration_note=f"Official ImageNet-C gaussian_noise c[{lvl - 1}]={val}.",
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


@imagenet_c_registry.register
class ImageNetCShotNoise(BaseCorruption):
    """ImageNet-C reference ``shot_noise`` (c = [60, 25, 12, 5, 3])."""

    name = "shot_noise"
    category = "noise"
    description = "ImageNet-C reference Poisson shot noise."
    schedule_type = "benchmark_imagenet_c"
    reference = _REFERENCE

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        scales = (60.0, 25.0, 12.0, 5.0, 3.0)
        return {
            lvl: SeveritySpec(
                level=lvl,
                params={"c": val},
                calibration_note=f"Official ImageNet-C shot_noise c[{lvl - 1}]={val}.",
                measurable_target=f"c={val}",
            )
            for lvl, val in enumerate(scales, start=1)
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        c = float(params["c"])
        if not np.isfinite(c) or c <= 0.0:
            raise InvalidParameterError(f"c must be strictly positive and finite, got {c}.")
        return {"c": c}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        c = params["c"]
        sampled = rng.poisson(np.maximum(image, 0.0) * c).astype(np.float32) / np.float32(c)
        out: np.ndarray = np.clip(sampled, 0.0, 1.0).astype(np.float32, copy=False)
        return out


@imagenet_c_registry.register
class ImageNetCSpeckleNoise(BaseCorruption):
    """ImageNet-C validation ``speckle_noise`` (c = [0.15, 0.20, 0.35, 0.45, 0.60]).

    Validation-set corruption in ``hendrycks/robustness`` (extra validation split;
    not one of the 15 primary ImageNet-C evaluation corruptions).
    """

    name = "speckle_noise"
    category = "noise"
    description = (
        "ImageNet-C validation-split multiplicative speckle noise "
        "(extra validation corruption, not a primary 15-corruption test)."
    )
    schedule_type = "benchmark_imagenet_c"
    reference = (
        f"{_REFERENCE} (extra validation corruption; not in 15 primary evaluation corruptions)"
    )

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        scales = (0.15, 0.20, 0.35, 0.45, 0.60)
        return {
            lvl: SeveritySpec(
                level=lvl,
                params={"std": val},
                calibration_note=(
                    f"ImageNet-C validation speckle_noise c[{lvl - 1}]={val} (not primary 15)."
                ),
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
        out: np.ndarray = np.clip(image + image * noise, 0.0, 1.0).astype(np.float32, copy=False)
        return out


@imagenet_c_registry.register
class ImageNetCImpulseNoise(BaseCorruption):
    """ImageNet-C ``impulse_noise`` (per-channel s&p, c = [0.03, 0.06, 0.09, 0.17, 0.27])."""

    name = "impulse_noise"
    category = "noise"
    description = "ImageNet-C reference impulse noise (per-channel salt-and-pepper)."
    schedule_type = "benchmark_imagenet_c"
    reference = _REFERENCE

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        amounts = (0.03, 0.06, 0.09, 0.17, 0.27)
        return {
            lvl: SeveritySpec(
                level=lvl,
                params={"amount": val},
                calibration_note=f"Official ImageNet-C impulse_noise c[{lvl - 1}]={val}.",
                measurable_target=f"amount={val}",
            )
            for lvl, val in enumerate(amounts, start=1)
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        amount = float(params["amount"])
        if not np.isfinite(amount) or amount < 0.0 or amount > 1.0:
            raise InvalidParameterError(f"amount must be in [0.0, 1.0], got {amount}.")
        return {"amount": amount}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        amount = params["amount"]
        out = image.copy()
        # Matches skimage.util.random_noise(..., mode='s&p', amount=c, salt_vs_pepper=0.5)
        draw = rng.random(image.shape)
        half = amount * 0.5
        out[draw < half] = 1.0
        out[(draw >= half) & (draw < amount)] = 0.0
        return out


@imagenet_c_registry.register
class ImageNetCDefocusBlur(BaseCorruption):
    """ImageNet-C reference ``defocus_blur`` using ``disk(radius, alias_blur)``."""

    name = "defocus_blur"
    category = "blur"
    description = "ImageNet-C reference disk-kernel defocus blur."
    schedule_type = "benchmark_imagenet_c"
    reference = _REFERENCE

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        specs = ((3, 0.1), (4, 0.5), (6, 0.5), (8, 0.5), (10, 0.5))
        return {
            lvl: SeveritySpec(
                level=lvl,
                params={"radius": float(rad), "alias_blur": float(ab)},
                calibration_note=f"Official ImageNet-C defocus_blur c[{lvl - 1}]=({rad}, {ab}).",
                measurable_target=f"radius={rad}, alias_blur={ab}",
            )
            for lvl, (rad, ab) in enumerate(specs, start=1)
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        radius = float(params["radius"])
        alias_blur = float(params["alias_blur"])
        if not np.isfinite(radius) or radius <= 0.0:
            raise InvalidParameterError(f"radius must be > 0, got {radius}.")
        if not np.isfinite(alias_blur) or alias_blur <= 0.0:
            raise InvalidParameterError(f"alias_blur must be > 0, got {alias_blur}.")
        return {"radius": radius, "alias_blur": alias_blur}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng
        kernel = _imagenet_c_disk(params["radius"], params["alias_blur"])
        if image.ndim == 2:
            blurred = cv2.filter2D(image, -1, kernel)
        else:
            channels = [cv2.filter2D(image[:, :, ch], -1, kernel) for ch in range(image.shape[2])]
            blurred = np.stack(channels, axis=2)
        out: np.ndarray = np.clip(blurred.astype(np.float32), 0.0, 1.0).astype(
            np.float32, copy=False
        )
        return out


@imagenet_c_registry.register
class ImageNetCZoomBlur(BaseCorruption):
    """ImageNet-C reference ``zoom_blur`` using ``clipped_zoom``."""

    name = "zoom_blur"
    category = "blur"
    description = "ImageNet-C reference radial zoom blur via scipy.ndimage.zoom."
    schedule_type = "benchmark_imagenet_c"
    reference = _REFERENCE

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        specs = (
            (1.11, 0.01),
            (1.16, 0.01),
            (1.21, 0.02),
            (1.26, 0.02),
            (1.31, 0.03),
        )
        return {
            lvl: SeveritySpec(
                level=lvl,
                params={"stop": stop, "step": step},
                calibration_note=f"Official ImageNet-C zoom_blur np.arange(1, {stop}, {step}).",
                measurable_target=f"stop={stop}, step={step}",
            )
            for lvl, (stop, step) in enumerate(specs, start=1)
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        stop = float(params["stop"])
        step = float(params["step"])
        if not np.isfinite(stop) or stop <= 1.0:
            raise InvalidParameterError(f"stop must be > 1.0, got {stop}.")
        if not np.isfinite(step) or step <= 0.0:
            raise InvalidParameterError(f"step must be > 0.0, got {step}.")
        return {"stop": stop, "step": step}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng
        zooms = np.arange(1.0, params["stop"], params["step"])
        out = np.zeros_like(image, dtype=np.float32)
        for z in zooms:
            out += _imagenet_c_clipped_zoom(image, float(z))
        combined = (image + out) / np.float32(len(zooms) + 1)
        result: np.ndarray = np.clip(combined, 0.0, 1.0).astype(np.float32, copy=False)
        return result


@imagenet_c_registry.register
class ImageNetCBrightness(BaseCorruption):
    """ImageNet-C reference ``brightness`` adding c in HSV Value channel."""

    name = "brightness"
    category = "lighting"
    description = "ImageNet-C reference HSV Value-channel additive brightness."
    schedule_type = "benchmark_imagenet_c"
    reference = _REFERENCE

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        offsets = (0.1, 0.2, 0.3, 0.4, 0.5)
        return {
            lvl: SeveritySpec(
                level=lvl,
                params={"delta": val},
                calibration_note=(
                    f"Official ImageNet-C brightness c[{lvl - 1}]={val} (HSV V-channel)."
                ),
                measurable_target=f"delta={val}",
            )
            for lvl, val in enumerate(offsets, start=1)
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        delta = float(params["delta"])
        if not np.isfinite(delta) or abs(delta) > 1.0:
            raise InvalidParameterError(f"delta must be in [-1.0, 1.0], got {delta}.")
        return {"delta": delta}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng
        delta = params["delta"]
        if image.ndim == 2:
            out_g: np.ndarray = np.clip(image + np.float32(delta), 0.0, 1.0).astype(
                np.float32, copy=False
            )
            return out_g
        hsv = _rgb_to_hsv_unit(image)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] + delta, 0.0, 1.0)
        return _hsv_to_rgb_unit(hsv)


@imagenet_c_registry.register
class ImageNetCContrast(BaseCorruption):
    """ImageNet-C reference ``contrast`` (c = [0.4, 0.3, 0.2, 0.1, 0.05])."""

    name = "contrast"
    category = "lighting"
    description = "ImageNet-C reference global mean-centered contrast scaling."
    schedule_type = "benchmark_imagenet_c"
    reference = _REFERENCE

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        factors = (0.4, 0.3, 0.2, 0.1, 0.05)
        return {
            lvl: SeveritySpec(
                level=lvl,
                params={"factor": val},
                calibration_note=f"Official ImageNet-C contrast c[{lvl - 1}]={val}.",
                measurable_target=f"factor={val}",
            )
            for lvl, val in enumerate(factors, start=1)
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        factor = float(params["factor"])
        if not np.isfinite(factor) or factor < 0.0:
            raise InvalidParameterError(f"factor must be non-negative and finite, got {factor}.")
        return {"factor": factor}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng
        means = np.mean(image, axis=(0, 1), keepdims=True, dtype=np.float32)
        scaled = (image - means) * np.float32(params["factor"]) + means
        out: np.ndarray = np.clip(scaled, 0.0, 1.0).astype(np.float32, copy=False)
        return out


@imagenet_c_registry.register
class ImageNetCPixelate(BaseCorruption):
    """ImageNet-C reference ``pixelate`` using PIL ``BOX`` downscale/upscale."""

    name = "pixelate"
    category = "digital"
    description = "ImageNet-C reference PIL BOX-filter pixelation."
    schedule_type = "benchmark_imagenet_c"
    reference = _REFERENCE

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        scales = (0.6, 0.5, 0.4, 0.3, 0.25)
        return {
            lvl: SeveritySpec(
                level=lvl,
                params={"scale": val},
                calibration_note=f"Official ImageNet-C pixelate c[{lvl - 1}]={val} (PIL BOX).",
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


@imagenet_c_registry.register
class ImageNetCJpegCompression(BaseCorruption):
    """ImageNet-C reference ``jpeg_compression`` (c = [25, 18, 15, 10, 7])."""

    name = "jpeg_compression"
    category = "digital"
    description = "ImageNet-C reference PIL JPEG compression."
    schedule_type = "benchmark_imagenet_c"
    reference = _REFERENCE

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        qualities = (25, 18, 15, 10, 7)
        return {
            lvl: SeveritySpec(
                level=lvl,
                params={"quality": q},
                calibration_note=f"Official ImageNet-C jpeg_compression c[{lvl - 1}]={q}.",
                measurable_target=f"quality={q}",
            )
            for lvl, q in enumerate(qualities, start=1)
        }

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        q = params["quality"]
        if isinstance(q, bool) or not isinstance(q, int) or q < 1 or q > 100:
            raise InvalidParameterError(f"quality must be an int in [1, 100], got {q!r}.")
        return {"quality": q}

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        del rng
        uint8_img = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
        pil_mode = "L" if uint8_img.ndim == 2 else "RGB"
        pil_img = Image.fromarray(uint8_img, mode=pil_mode)
        buf = BytesIO()
        pil_img.save(buf, format="JPEG", quality=params["quality"])
        buf.seek(0)
        with Image.open(buf) as decoded:
            arr = np.asarray(decoded.convert(pil_mode), dtype=np.float32) / 255.0
        out: np.ndarray = np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)
        return out
