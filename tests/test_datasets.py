"""Tests for the Phase 4 non-destructive, reproducible dataset processor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from degradelab import DegradationPipeline, InvalidParameterError
from degradelab.datasets import DatasetManifest, discover_dataset_files, process_dataset
from degradelab.utils.io import load_image, save_image
from degradelab.utils.metadata import load_metadata, metadata_path_for_image


def _write_test_image(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(arr, path, overwrite=True)


def test_dataset_nested_structure_and_all_supported_formats(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
    gray_uint8: np.ndarray,
) -> None:
    in_dir = tmp_path / "clean"
    out_dir = tmp_path / "degraded"

    files = {
        "class_a/img1.png": rgb_uint8,
        "class_a/nested/img2.jpg": rgb_uint8,
        "class_b/img3.bmp": rgb_uint8,
        "class_b/img4.tif": gray_uint8,
        "class_c/img5.webp": rgb_uint8,
    }
    for rel, img in files.items():
        _write_test_image(in_dir / rel, img)

    pipeline = DegradationPipeline([("gaussian_noise", 2), ("low_light", 2)], seed=42)
    manifest = process_dataset(in_dir, out_dir, pipeline, save_sidecar_metadata=True)

    assert manifest.summary.total_discovered == 5
    assert manifest.summary.processed == 5
    assert manifest.summary.failed == 0
    assert manifest.summary.skipped_existing == 0
    assert manifest.summary.skipped_unsupported == 0

    for rel in files:
        out_file = out_dir / rel
        assert out_file.exists()
        assert metadata_path_for_image(out_file).exists()
        loaded_meta = load_metadata(metadata_path_for_image(out_file))
        assert loaded_meta.image_id == Path(rel).as_posix()

    entry_by_rel = {e.relative_path: e for e in manifest.entries}
    assert entry_by_rel["class_a/img1.png"].class_label == "class_a"
    assert entry_by_rel["class_a/nested/img2.jpg"].class_label == "class_a"
    assert entry_by_rel["class_b/img3.bmp"].class_label == "class_b"

    reloaded_manifest = DatasetManifest.load(out_dir / "manifest.json")
    assert reloaded_manifest.summary.processed == 5
    assert len(reloaded_manifest.entries) == 5


def test_dataset_reproducible_regardless_of_discovery_order(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_a = tmp_path / "in_a"
    in_b = tmp_path / "in_b"
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"

    for root in (in_a, in_b):
        _write_test_image(root / "cats/c1.png", rgb_uint8)
        _write_test_image(root / "dogs/d1.png", rgb_uint8)
    # Add an extra earlier-alphabetical file in dataset B so positional indices shift
    _write_test_image(in_b / "ants/a0.png", rgb_uint8)

    pipeline = DegradationPipeline(profile="nighttime_surveillance", seed=123)

    # Reverse raw rglob order for run A to prove filesystem iteration order has no effect
    orig_rglob = Path.rglob

    def _reversed_rglob(self: Path, pattern: str) -> list[Path]:
        return list(reversed(list(orig_rglob(self, pattern))))

    monkeypatch.setattr(Path, "rglob", _reversed_rglob)
    manifest_a = process_dataset(in_a, out_a, pipeline)
    monkeypatch.undo()

    manifest_b = process_dataset(in_b, out_b, pipeline)

    assert np.array_equal(load_image(out_a / "cats/c1.png"), load_image(out_b / "cats/c1.png"))
    assert np.array_equal(load_image(out_a / "dogs/d1.png"), load_image(out_b / "dogs/d1.png"))

    seeds_a = {e.image_id: e.image_seed for e in manifest_a.entries}
    seeds_b = {e.image_id: e.image_seed for e in manifest_b.entries}
    assert seeds_a["cats/c1.png"] == seeds_b["cats/c1.png"]
    assert seeds_a["dogs/d1.png"] == seeds_b["dogs/d1.png"]


def test_dataset_repeated_run_overwrite_protection_and_explicit_overwrite(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
) -> None:
    in_dir = tmp_path / "clean"
    out_dir = tmp_path / "degraded"
    src_file = in_dir / "cls/sample.png"
    _write_test_image(src_file, rgb_uint8)
    src_bytes_before = src_file.read_bytes()

    p1 = DegradationPipeline([("low_light", 2)], seed=10)
    m1 = process_dataset(in_dir, out_dir, p1)
    assert m1.summary.processed == 1
    first_out_bytes = (out_dir / "cls/sample.png").read_bytes()

    # Repeated run with overwrite=False must protect existing output
    p2 = DegradationPipeline([("low_light", 5)], seed=10)
    m2 = process_dataset(in_dir, out_dir, p2, overwrite=False)
    assert m2.summary.processed == 0
    assert m2.summary.skipped_existing == 1
    assert (out_dir / "cls/sample.png").read_bytes() == first_out_bytes

    # Explicit overwrite=True replaces existing output
    m3 = process_dataset(in_dir, out_dir, p2, overwrite=True)
    assert m3.summary.processed == 1
    assert m3.summary.skipped_existing == 0
    assert (out_dir / "cls/sample.png").read_bytes() != first_out_bytes

    # Source file must remain completely untouched
    assert src_file.read_bytes() == src_bytes_before


def test_dataset_dry_run_writes_nothing(tmp_path: Path, rgb_uint8: np.ndarray) -> None:
    in_dir = tmp_path / "clean"
    out_dir = tmp_path / "dry_out"
    _write_test_image(in_dir / "a.png", rgb_uint8)

    pipeline = DegradationPipeline([("gaussian_blur", 2)], seed=42)
    manifest = process_dataset(in_dir, out_dir, pipeline, dry_run=True)

    assert manifest.dry_run is True
    assert manifest.summary.dry_run_planned == 1
    assert manifest.summary.processed == 0
    assert not out_dir.exists()


def test_dataset_corrupted_and_unsupported_files_do_not_abort(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
) -> None:
    in_dir = tmp_path / "clean"
    out_dir = tmp_path / "out"
    _write_test_image(in_dir / "valid/ok.png", rgb_uint8)
    (in_dir / "valid/corrupt.jpg").parent.mkdir(parents=True, exist_ok=True)
    (in_dir / "valid/corrupt.jpg").write_bytes(b"not-a-valid-jpeg")
    (in_dir / "valid/notes.txt").write_text("metadata note", encoding="utf-8")
    (in_dir / "valid/anim.gif").write_bytes(b"GIF89a")

    pipeline = DegradationPipeline([("gaussian_noise", 1)], seed=5)
    manifest = process_dataset(in_dir, out_dir, pipeline)

    assert manifest.summary.total_discovered == 4
    assert manifest.summary.processed == 1
    assert manifest.summary.failed == 1
    assert manifest.summary.skipped_unsupported == 2
    assert (out_dir / "valid/ok.png").exists()

    by_id = {e.image_id: e for e in manifest.entries}
    assert by_id["valid/corrupt.jpg"].status == "failed"
    assert by_id["valid/corrupt.jpg"].error is not None
    assert by_id["valid/notes.txt"].status == "skipped_unsupported"
    assert by_id["valid/anim.gif"].status == "skipped_unsupported"


def test_dataset_empty_directory(tmp_path: Path) -> None:
    in_dir = tmp_path / "empty_in"
    out_dir = tmp_path / "empty_out"
    in_dir.mkdir()

    pipeline = DegradationPipeline([("gaussian_noise", 1)], seed=42)
    manifest = process_dataset(in_dir, out_dir, pipeline)

    assert manifest.summary.total_discovered == 0
    assert manifest.summary.processed == 0
    assert manifest.entries == []
    assert (out_dir / "manifest.json").exists()


def test_dataset_output_inside_input_excludes_recursion_and_same_dir_fails(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
) -> None:
    in_dir = tmp_path / "dataset"
    _write_test_image(in_dir / "clean/img.png", rgb_uint8)

    pipeline = DegradationPipeline([("low_light", 2)], seed=42)

    with pytest.raises(InvalidParameterError, match="same as input"):
        process_dataset(in_dir, in_dir, pipeline)

    nested_out = in_dir / "degraded"
    m1 = process_dataset(in_dir, nested_out, pipeline)
    assert m1.summary.processed == 1

    # Running a second time must NOT discover degraded/clean/img.png or degraded/manifest.json
    supported, unsupported = discover_dataset_files(in_dir, excluded_dirs=(nested_out,))
    assert len(supported) == 1
    assert unsupported == []


def test_atomic_write_failure_preserves_existing_file_and_cleans_temp(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "existing.png"
    save_image(rgb_uint8, target)
    original_bytes = target.read_bytes()

    def _failing_save(*args: Any, **kwargs: Any) -> None:
        raise OSError("Simulated write interruption")

    monkeypatch.setattr(Image.Image, "save", _failing_save)
    with pytest.raises(OSError, match="Simulated write interruption"):
        save_image(rgb_uint8, target, overwrite=True)

    # Original file remains intact and no temp files are left behind
    assert target.read_bytes() == original_bytes
    assert [p.name for p in tmp_path.iterdir()] == ["existing.png"]


def test_dataset_handles_write_failure_per_image(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    _write_test_image(in_dir / "a.png", rgb_uint8)
    _write_test_image(in_dir / "b.png", rgb_uint8)

    orig_save = save_image

    def _fail_on_a(image: np.ndarray, path: str | Path, **kwargs: Any) -> Path:
        if Path(path).name == "a.png":
            raise OSError("Simulated disk error on a.png")
        return orig_save(image, path, **kwargs)

    monkeypatch.setattr("degradelab.datasets.processor.save_image", _fail_on_a)
    manifest = process_dataset(in_dir, out_dir, DegradationPipeline([("low_light", 1)], seed=7))

    assert manifest.summary.processed == 1
    assert manifest.summary.failed == 1
    assert not (out_dir / "a.png").exists()
    assert (out_dir / "b.png").exists()


def test_dataset_paths_with_spaces_and_non_ascii(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
) -> None:
    in_dir = tmp_path / "input data"
    out_dir = tmp_path / "output data"
    rel = Path("class with spaces/café_画像_01.png")
    _write_test_image(in_dir / rel, rgb_uint8)

    pipeline = DegradationPipeline([("gaussian_noise", 2)], seed=42)
    manifest = process_dataset(in_dir, out_dir, pipeline)

    assert manifest.summary.processed == 1
    assert (out_dir / rel).exists()
    assert manifest.entries[0].image_id == "class with spaces/café_画像_01.png"
    assert manifest.entries[0].class_label == "class with spaces"
