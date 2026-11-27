"""Image I/O utilities for loading and saving images in RGB or grayscale."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from degradelab.core.base import InvalidImageError

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)


def is_image_file(path: Path) -> bool:
    """Return ``True`` if ``path`` is an existing file with a supported image extension."""
    return path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def load_image(
    path: str | Path,
    *,
    mode: Literal["preserve", "rgb", "grayscale"] = "preserve",
) -> np.ndarray:
    """Load an image file into a ``uint8`` NumPy array (RGB order for color images).

    Args:
        path: Path to the image file.
        mode: Channel handling mode:
            - ``"preserve"``: Keep grayscale ``(H, W)``, RGB ``(H, W, 3)``, or RGBA ``(H, W, 4)``.
              Palette (``P``) or CMYK images are converted to RGB/RGBA.
            - ``"rgb"``: Convert to 3-channel RGB ``(H, W, 3)``.
            - ``"grayscale"``: Convert to 2D grayscale ``(H, W)``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        InvalidImageError: If the file cannot be decoded as a valid image.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Image file not found: {file_path}")
    if not file_path.is_file():
        raise InvalidImageError(f"Expected a file path, got directory or special file: {file_path}")

    try:
        with Image.open(file_path) as img:
            transposed = ImageOps.exif_transpose(img)
            if mode == "rgb":
                converted = transposed.convert("RGB")
            elif mode == "grayscale":
                converted = transposed.convert("L")
            elif mode == "preserve":
                if transposed.mode in ("L", "RGB", "RGBA"):
                    converted = transposed
                elif transposed.mode == "LA":
                    converted = transposed.convert("L")
                elif "transparency" in transposed.info:
                    converted = transposed.convert("RGBA")
                else:
                    converted = transposed.convert("RGB")
            else:
                raise InvalidImageError(f"Unsupported load mode: {mode!r}.")

            array = np.asarray(converted)
            if array.dtype != np.uint8:
                array = np.clip(array, 0, 255).astype(np.uint8)
            return np.ascontiguousarray(array)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Failed to read image '{file_path}': {exc}") from exc


def save_image(
    image: np.ndarray,
    path: str | Path,
    *,
    create_parents: bool = True,
    overwrite: bool = False,
    quality: int = 95,
) -> Path:
    """Save a NumPy image array to disk without overwriting existing files by default.

    Args:
        image: Image array (``uint8`` or ``float32``/``float64`` in ``[0, 1]``).
        path: Output file path.
        create_parents: Create parent directories if missing.
        overwrite: Allow overwriting an existing file at ``path``.
        quality: JPEG/WebP quality (1-100) when saving lossy formats.

    Returns:
        Resolved output ``Path``.
    """
    out_path = Path(path)
    if out_path.is_dir():
        raise InvalidImageError(
            f"Output path is a directory, expected an image file path: '{out_path}'."
        )
    suffix = out_path.suffix.lower()
    if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
        raise InvalidImageError(
            f"Unsupported output image format '{suffix or '(none)'}'. "
            f"Supported formats: {supported}."
        )
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing file '{out_path}'. Pass overwrite=True to replace."
        )
    if create_parents:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    if not isinstance(image, np.ndarray) or image.size == 0:
        raise InvalidImageError("Cannot save an empty or non-ndarray image.")

    if np.issubdtype(image.dtype, np.floating):
        if not np.all(np.isfinite(image)):
            raise InvalidImageError("Cannot save floating-point image with NaN or Inf values.")
        uint8_img = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    elif image.dtype == np.uint8:
        uint8_img = image
    elif image.dtype == np.uint16:
        uint8_img = np.rint(image.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)
    else:
        raise InvalidImageError(f"Unsupported dtype '{image.dtype}' for saving image.")

    if uint8_img.ndim == 3 and uint8_img.shape[2] == 1:
        uint8_img = uint8_img[:, :, 0]

    pil_img = Image.fromarray(uint8_img)
    suffix = out_path.suffix.lower()

    # Write to a sibling temporary file and atomically replace on success so
    # interrupted or failed writes never leave partial files at out_path.
    fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent,
        prefix=f".{out_path.stem}_",
        suffix=suffix or ".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        if suffix in (".jpg", ".jpeg", ".webp"):
            clamped_quality = int(max(1, min(100, quality)))
            if suffix in (".jpg", ".jpeg") and pil_img.mode == "RGBA":
                pil_img = pil_img.convert("RGB")
            pil_img.save(tmp_path, quality=clamped_quality)
        else:
            pil_img.save(tmp_path)
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path
