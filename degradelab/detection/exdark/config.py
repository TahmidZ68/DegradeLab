"""Configuration schema and YAML loader for ExDark benchmark audit and splitting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from degradelab.core.base import InvalidParameterError
from degradelab.detection.exdark.mapping import LabelSpace
from degradelab.detection.exdark.splits import SplitStrategy


class ExDarkBenchmarkConfig(BaseModel):
    """Reproducible configuration for ExDark dataset integration, splitting, and auditing."""

    model_config = ConfigDict(extra="forbid")

    benchmark_name: str = Field(default="exdark_low_light", min_length=1)
    exdark_root: Path
    images_dir: Path | None = None
    annotations_dir: Path | None = None
    imageclasslist_path: Path | None = None
    output_dir: Path = Path("experiments/runs/exdark_benchmark")
    label_space: LabelSpace = "exdark"
    exclude_ambiguous_classes: bool = False
    include_ignore_boxes: bool = False
    min_box_area: float = Field(default=1.0, gt=0.0)
    split_strategy: SplitStrategy = "stratified"
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15)
    split_seed: int = Field(default=42, ge=0)
    export_coco_splits: bool = True
    max_visualization_samples: int = Field(default=6, ge=1)
    overwrite: bool = False

    @field_validator("split_seed", mode="before")
    @classmethod
    def _reject_bool_seed(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("split_seed must be a non-negative integer.")
        return value

    @model_validator(mode="after")
    def _validate_ratios(self) -> ExDarkBenchmarkConfig:
        if any(r < 0.0 for r in self.split_ratios) or abs(sum(self.split_ratios) - 1.0) > 1e-6:
            raise ValueError(
                f"split_ratios must be non-negative and sum to 1.0, got {self.split_ratios}."
            )
        return self


def load_exdark_config(path: str | Path) -> ExDarkBenchmarkConfig:
    """Load and validate an ``ExDarkBenchmarkConfig`` from YAML or JSON."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"ExDark benchmark config not found: {cfg_path}")
    raw_text = cfg_path.read_text(encoding="utf-8")
    raw = (
        yaml.safe_load(raw_text)
        if cfg_path.suffix.lower() in (".yaml", ".yml")
        else json.loads(raw_text)
    )
    if not isinstance(raw, dict):
        raise InvalidParameterError(f"ExDark config '{cfg_path}' must be a mapping.")
    return ExDarkBenchmarkConfig.model_validate(raw)
