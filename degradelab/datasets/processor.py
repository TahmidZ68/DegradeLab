"""Non-destructive, reproducible dataset processing engine."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from degradelab.core.base import InvalidParameterError
from degradelab.core.config import TransformationRecord
from degradelab.core.pipeline import DegradationPipeline
from degradelab.core.random import SeedManager
from degradelab.utils.io import SUPPORTED_IMAGE_EXTENSIONS, load_image, save_image
from degradelab.utils.logging import get_logger
from degradelab.utils.metadata import (
    atomic_write_text,
    metadata_path_for_image,
    save_metadata,
    utc_timestamp_iso,
)
from degradelab.version import __version__

logger = get_logger("degradelab.datasets")

EntryStatus = Literal[
    "processed",
    "failed",
    "skipped_existing",
    "skipped_unsupported",
    "dry_run",
]


class DatasetManifestEntry(BaseModel):
    """Per-file record inside a dataset processing manifest."""

    model_config = ConfigDict(extra="forbid")

    source_path: str
    relative_path: str
    output_path: str | None = None
    image_id: str
    class_label: str | None = None
    image_seed: int | None = None
    status: EntryStatus
    transformations: list[TransformationRecord] = Field(default_factory=list)
    error: str | None = None
    package_version: str = __version__


class DatasetProcessingSummary(BaseModel):
    """Aggregate counters for a dataset processing run."""

    model_config = ConfigDict(extra="forbid")

    total_discovered: int = Field(ge=0)
    processed: int = Field(ge=0)
    failed: int = Field(ge=0)
    skipped_existing: int = Field(ge=0)
    skipped_unsupported: int = Field(ge=0)
    dry_run_planned: int = Field(ge=0)
    duration_ms: float = Field(ge=0.0)


class DatasetManifest(BaseModel):
    """Machine-readable JSON manifest for a dataset processing execution."""

    model_config = ConfigDict(extra="forbid")

    manifest_version: str = "1.0"
    library_version: str = __version__
    created_at_utc: str
    input_dir: str
    output_dir: str
    base_seed: int = Field(ge=0)
    pipeline_config: dict[str, Any]
    dry_run: bool = False
    overwrite: bool = False
    summary: DatasetProcessingSummary
    entries: list[DatasetManifestEntry] = Field(default_factory=list)

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write manifest JSON atomically to ``path``."""
        payload = json.dumps(self.model_dump(mode="json"), indent=2) + "\n"
        return atomic_write_text(path, payload, overwrite=overwrite)

    @classmethod
    def load(cls, path: str | Path) -> DatasetManifest:
        """Load and validate a ``DatasetManifest`` from a JSON file."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Manifest file not found: {in_path}")
        raw = json.loads(in_path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)


def _infer_class_label(relative_path: Path) -> str | None:
    """Infer top-level directory as class label when file is nested inside a subfolder."""
    parts = relative_path.parts
    if len(parts) >= 2:
        return parts[0]
    return None


def _is_within(child: Path, parent: Path) -> bool:
    """Return ``True`` if ``child`` equals or is located inside ``parent``."""
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def discover_dataset_files(
    input_dir: Path,
    *,
    excluded_dirs: tuple[Path, ...] = (),
) -> tuple[list[Path], list[Path]]:
    """Recursively discover files in ``input_dir`` sorted deterministically by relative path.

    Returns:
        Tuple of ``(supported_image_paths, unsupported_file_paths)`` sorted by
        POSIX relative path so ordering is invariant across filesystems.
    """
    resolved_excluded = tuple(d.resolve() for d in excluded_dirs)
    supported: list[Path] = []
    unsupported: list[Path] = []

    for candidate in input_dir.rglob("*"):
        if not candidate.is_file():
            continue
        resolved_candidate = candidate.resolve()
        if any(_is_within(resolved_candidate, ex_dir) for ex_dir in resolved_excluded):
            continue
        if candidate.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            supported.append(candidate)
        else:
            unsupported.append(candidate)

    supported.sort(key=lambda p: p.relative_to(input_dir).as_posix())
    unsupported.sort(key=lambda p: p.relative_to(input_dir).as_posix())
    return supported, unsupported


def process_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    pipeline: DegradationPipeline,
    *,
    seed: int | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    preserve_structure: bool = True,
    save_sidecar_metadata: bool = False,
    manifest_path: str | Path | None = None,
    quality: int = 95,
    progress_callback: Callable[[int, int, Path], None] | None = None,
) -> DatasetManifest:
    """Process an image dataset directory non-destructively and reproducibly.

    Discovers images recursively, derives deterministic per-image seeds from stable
    relative POSIX paths (independent of discovery order), preserves directory and
    class-label layouts, protects existing outputs unless ``overwrite=True``, isolates
    per-image failures, and produces a machine-readable ``DatasetManifest``.
    """
    start_ns = time.perf_counter_ns()
    in_root = Path(input_dir)
    out_root = Path(output_dir)

    if not in_root.exists():
        raise FileNotFoundError(f"Input dataset directory not found: {in_root}")
    if not in_root.is_dir():
        raise InvalidParameterError(f"Input path must be a directory: {in_root}")

    resolved_in = in_root.resolve()
    resolved_out = out_root.resolve()
    if resolved_out == resolved_in:
        raise InvalidParameterError(
            "Output directory cannot be the same as input directory; "
            "source files must never be overwritten."
        )

    excluded_dirs: tuple[Path, ...] = ()
    if _is_within(resolved_out, resolved_in):
        logger.warning(
            "Output directory '%s' is inside input directory '%s'; "
            "excluding output subtree from discovery to prevent recursion.",
            out_root,
            in_root,
        )
        excluded_dirs = (resolved_out,)

    active_seed = seed if seed is not None else pipeline.seed
    seed_manager = SeedManager.create(active_seed)

    supported_files, unsupported_files = discover_dataset_files(
        in_root,
        excluded_dirs=excluded_dirs,
    )

    resolved_manifest_path = (
        Path(manifest_path) if manifest_path is not None else (out_root / "manifest.json")
    )

    entries: list[DatasetManifestEntry] = []
    processed_count = 0
    failed_count = 0
    skipped_existing_count = 0
    skipped_unsupported_count = 0
    dry_run_count = 0

    total_supported = len(supported_files)
    for idx, src_path in enumerate(supported_files, start=1):
        rel_path = src_path.relative_to(in_root)
        image_id = rel_path.as_posix()
        class_label = _infer_class_label(rel_path)
        out_path = out_root / rel_path if preserve_structure else out_root / src_path.name
        image_seed = seed_manager.seed_for_image(image_id)

        if progress_callback is not None:
            progress_callback(idx, total_supported, rel_path)

        if out_path.exists() and not overwrite:
            skipped_existing_count += 1
            entries.append(
                DatasetManifestEntry(
                    source_path=str(src_path),
                    relative_path=image_id,
                    output_path=str(out_path),
                    image_id=image_id,
                    class_label=class_label,
                    image_seed=image_seed,
                    status="skipped_existing",
                    error="Output file already exists (pass overwrite=True to replace).",
                )
            )
            continue

        if dry_run:
            dry_run_count += 1
            entries.append(
                DatasetManifestEntry(
                    source_path=str(src_path),
                    relative_path=image_id,
                    output_path=str(out_path),
                    image_id=image_id,
                    class_label=class_label,
                    image_seed=image_seed,
                    status="dry_run",
                )
            )
            continue

        try:
            image = load_image(src_path, mode="preserve")
            result = pipeline.apply_with_metadata(
                image,
                seed=seed_manager.base_seed,
                image_id=image_id,
            )
            save_image(result.image, out_path, overwrite=overwrite, quality=quality)
            if save_sidecar_metadata:
                meta_path = metadata_path_for_image(out_path, format="json")
                save_metadata(result.metadata, meta_path, overwrite=overwrite)
            processed_count += 1
            entries.append(
                DatasetManifestEntry(
                    source_path=str(src_path),
                    relative_path=image_id,
                    output_path=str(out_path),
                    image_id=image_id,
                    class_label=class_label,
                    image_seed=result.metadata.image_seed,
                    status="processed",
                    transformations=result.metadata.transformations,
                )
            )
        except Exception as exc:
            failed_count += 1
            logger.error("Failed processing '%s': %s", src_path, exc)
            entries.append(
                DatasetManifestEntry(
                    source_path=str(src_path),
                    relative_path=image_id,
                    output_path=str(out_path),
                    image_id=image_id,
                    class_label=class_label,
                    image_seed=image_seed,
                    status="failed",
                    error=str(exc),
                )
            )

    for unsup_path in unsupported_files:
        rel_path = unsup_path.relative_to(in_root)
        image_id = rel_path.as_posix()
        skipped_unsupported_count += 1
        entries.append(
            DatasetManifestEntry(
                source_path=str(unsup_path),
                relative_path=image_id,
                output_path=None,
                image_id=image_id,
                class_label=_infer_class_label(rel_path),
                image_seed=None,
                status="skipped_unsupported",
                error=f"Unsupported file extension '{unsup_path.suffix or '<none>'}'.",
            )
        )

    # Sort all manifest entries deterministically by relative_path
    entries.sort(key=lambda e: e.relative_path)

    duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    manifest = DatasetManifest(
        created_at_utc=utc_timestamp_iso(),
        input_dir=str(in_root),
        output_dir=str(out_root),
        base_seed=seed_manager.base_seed,
        pipeline_config=pipeline.to_dict(),
        dry_run=dry_run,
        overwrite=overwrite,
        summary=DatasetProcessingSummary(
            total_discovered=len(supported_files) + len(unsupported_files),
            processed=processed_count,
            failed=failed_count,
            skipped_existing=skipped_existing_count,
            skipped_unsupported=skipped_unsupported_count,
            dry_run_planned=dry_run_count,
            duration_ms=round(duration_ms, 3),
        ),
        entries=entries,
    )

    if not dry_run:
        out_root.mkdir(parents=True, exist_ok=True)
        manifest.save(resolved_manifest_path, overwrite=True)

    return manifest
