"""Serialization helpers for reproducibility and transformation metadata."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import yaml

from degradelab.core.config import ProcessingMetadata


def utc_timestamp_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def atomic_write_text(
    path: str | Path,
    content: str,
    *,
    overwrite: bool = False,
) -> Path:
    """Write UTF-8 text atomically via a temporary sibling file and ``os.replace``."""
    out_path = Path(path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file '{out_path}'.")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent,
        prefix=f".{out_path.stem}_",
        suffix=out_path.suffix or ".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def metadata_path_for_image(
    image_path: str | Path,
    *,
    format: Literal["json", "yaml"] = "json",
) -> Path:
    """Return the sidecar metadata path corresponding to ``image_path``."""
    path = Path(image_path)
    ext = ".meta.json" if format == "json" else ".meta.yaml"
    return path.with_name(f"{path.stem}{ext}")


def save_metadata(
    metadata: ProcessingMetadata,
    path: str | Path,
    *,
    format: Literal["json", "yaml", "auto"] = "auto",
    overwrite: bool = False,
) -> Path:
    """Write ``ProcessingMetadata`` atomically to JSON or YAML."""
    out_path = Path(path)
    resolved_format = format
    if resolved_format == "auto":
        resolved_format = "yaml" if out_path.suffix.lower() in (".yaml", ".yml") else "json"

    payload = metadata.model_dump(mode="json")
    content = (
        json.dumps(payload, indent=2, sort_keys=False) + "\n"
        if resolved_format == "json"
        else yaml.safe_dump(payload, sort_keys=False)
    )
    return atomic_write_text(out_path, content, overwrite=overwrite)


def load_metadata(path: str | Path) -> ProcessingMetadata:
    """Load and validate ``ProcessingMetadata`` from a JSON or YAML file."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {in_path}")
    text = in_path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text) if in_path.suffix.lower() in (".yaml", ".yml") else json.loads(text)
    return ProcessingMetadata.model_validate(raw)
