"""Tests for image and metadata I/O utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from degradelab.core.base import InvalidImageError
from degradelab.core.config import ProcessingMetadata, TransformationRecord
from degradelab.utils.io import is_image_file, load_image, save_image
from degradelab.utils.metadata import load_metadata, metadata_path_for_image, save_metadata


def test_save_and_load_rgb_and_grayscale(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
    gray_uint8: np.ndarray,
) -> None:
    rgb_path = tmp_path / "rgb.png"
    gray_path = tmp_path / "gray.png"

    save_image(rgb_uint8, rgb_path)
    save_image(gray_uint8, gray_path)

    assert is_image_file(rgb_path)
    loaded_rgb = load_image(rgb_path, mode="preserve")
    loaded_gray = load_image(gray_path, mode="preserve")

    np.testing.assert_array_equal(loaded_rgb, rgb_uint8)
    np.testing.assert_array_equal(loaded_gray, gray_uint8)


def test_save_image_refuses_overwrite_by_default(tmp_path: Path, rgb_uint8: np.ndarray) -> None:
    out_path = tmp_path / "img.png"
    save_image(rgb_uint8, out_path)

    with pytest.raises(FileExistsError):
        save_image(rgb_uint8, out_path)

    save_image(rgb_uint8, out_path, overwrite=True)


def test_load_image_invalid_and_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")

    corrupt_file = tmp_path / "corrupt.jpg"
    corrupt_file.write_bytes(b"not-a-valid-jpeg")
    with pytest.raises(InvalidImageError):
        load_image(corrupt_file)


def test_metadata_json_and_yaml_roundtrip(tmp_path: Path) -> None:
    meta = ProcessingMetadata(
        image_id="sample.png",
        original_shape=(64, 64, 3),
        original_dtype="uint8",
        output_shape=(64, 64, 3),
        output_dtype="uint8",
        base_seed=42,
        library_version="0.1.0",
        timestamp_utc="2026-11-26T00:00:00+00:00",
        transformations=[
            TransformationRecord(
                step_index=0,
                corruption="gaussian_noise",
                category="noise",
                severity=3,
                params={"std": 0.08},
                seed=123456,
                schedule_type="degradelab",
            )
        ],
    )

    json_path = metadata_path_for_image(tmp_path / "sample.png", format="json")
    yaml_path = metadata_path_for_image(tmp_path / "sample.png", format="yaml")

    save_metadata(meta, json_path)
    save_metadata(meta, yaml_path)

    assert load_metadata(json_path) == meta
    assert load_metadata(yaml_path) == meta
