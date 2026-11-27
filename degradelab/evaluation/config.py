"""Configuration schemas for robustness evaluation experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from degradelab.evaluation.base import PreprocessingConfig


class PreDegradedDatasetSpec(BaseModel):
    """Reference to an already-degraded dataset directory to evaluate against clean labels."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    path: Path


class ClassificationExperimentConfig(BaseModel):
    """Reproducible configuration for a classification robustness evaluation experiment."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str = "classification_robustness"
    dataset_dir: Path
    output_dir: Path
    seed: int = Field(default=42, ge=0)
    batch_size: int = Field(default=32, ge=1)
    device: str = "auto"
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    class_names: list[str] | None = None
    corruptions: list[str] = Field(default_factory=list)
    severities: list[int] = Field(default_factory=lambda: [1, 2, 3, 4, 5])
    profiles: list[str] = Field(default_factory=list)
    pre_degraded_datasets: list[PreDegradedDatasetSpec] = Field(default_factory=list)
    fail_fast: bool = True
    save_json: bool = True
    save_csv: bool = True
    save_predictions: bool = False
    overwrite: bool = False
    split_label: Literal["test", "val", "evaluation"] = "evaluation"

    @field_validator("seed", "batch_size", mode="before")
    @classmethod
    def _reject_bool(cls, v: int) -> int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("seed and batch_size must be integers.")
        return v

    @field_validator("severities")
    @classmethod
    def _validate_severities(cls, values: list[int]) -> list[int]:
        for s in values:
            if isinstance(s, bool) or s < 1 or s > 5:
                raise ValueError(f"Each severity must be an integer in 1..5, got {s!r}.")
        return values
