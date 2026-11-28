"""Pydantic configuration schemas for reproducible object detection baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from degradelab.core.base import InvalidParameterError
from degradelab.core.config import CorruptionStepConfig
from degradelab.utils.metadata import atomic_write_text


def _reject_bool_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}.")
    return value


class DatasetConfig(BaseModel):
    """Paths and filtering options for COCO-format training and validation datasets."""

    model_config = ConfigDict(extra="forbid")

    train_images_dir: Path
    train_annotations: Path
    val_images_dir: Path
    val_annotations: Path
    include_crowd: bool = False
    min_box_area: float = Field(default=1.0, gt=0.0)
    class_names: list[str] | None = None


class TransformConfig(BaseModel):
    """Bounding-box-aware image and target transform settings."""

    model_config = ConfigDict(extra="forbid")

    horizontal_flip_prob: float = Field(default=0.5, ge=0.0, le=1.0)
    resize_to: tuple[int, int] | None = None  # (height, width)
    allow_geometric_degradations: bool = False

    @field_validator("resize_to")
    @classmethod
    def _validate_resize_to(cls, value: tuple[int, int] | None) -> tuple[int, int] | None:
        if value is not None and (value[0] < 1 or value[1] < 1):
            raise ValueError(f"resize_to dimensions must be >= 1, got {value}.")
        return value


class DegradationConfig(BaseModel):
    """Configuration for integrating DegradeLab photometric degradations."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    profile: str | None = None
    steps: list[CorruptionStepConfig] = Field(default_factory=list)
    apply_to_train: bool = False
    apply_to_val: bool = True
    seed_offset: int = Field(default=0, ge=0)

    @field_validator("seed_offset", mode="before")
    @classmethod
    def _validate_seed_offset(cls, value: Any) -> int:
        return _reject_bool_int(value, field_name="seed_offset")

    @model_validator(mode="after")
    def _validate_source(self) -> DegradationConfig:
        if self.profile is not None and self.steps:
            raise ValueError("Specify either 'profile' or 'steps' in DegradationConfig, not both.")
        if self.enabled and self.profile is None and not self.steps:
            raise ValueError(
                "DegradationConfig.enabled=True requires either 'profile' or non-empty 'steps'."
            )
        return self


class ModelConfig(BaseModel):
    """Torchvision Faster R-CNN detector hyperparameters."""

    model_config = ConfigDict(extra="forbid")

    architecture: Literal["fasterrcnn_resnet50_fpn_v2", "fasterrcnn_resnet50_fpn"] = (
        "fasterrcnn_resnet50_fpn_v2"
    )
    pretrained: bool = True
    pretrained_backbone: bool = True
    trainable_backbone_layers: int | None = Field(default=None, ge=0, le=5)
    num_classes: int | None = Field(default=None, ge=2)
    preserve_coco_head_if_compatible: bool = False
    min_size: int = Field(default=800, ge=32)
    max_size: int = Field(default=1333, ge=32)
    box_score_thresh: float = Field(default=0.05, ge=0.0, le=1.0)
    box_nms_thresh: float = Field(default=0.5, ge=0.0, le=1.0)
    box_detections_per_img: int = Field(default=100, ge=1)

    @model_validator(mode="after")
    def _validate_sizes(self) -> ModelConfig:
        if self.min_size > self.max_size:
            raise ValueError(
                f"min_size ({self.min_size}) must be <= max_size ({self.max_size})."
            )
        return self


class OptimizerConfig(BaseModel):
    """Optimizer hyperparameters."""

    model_config = ConfigDict(extra="forbid")

    name: Literal["sgd", "adamw"] = "sgd"
    lr: float = Field(default=0.005, gt=0.0)
    momentum: float = Field(default=0.9, ge=0.0, lt=1.0)
    weight_decay: float = Field(default=0.0005, ge=0.0)


class SchedulerConfig(BaseModel):
    """Learning-rate scheduler hyperparameters."""

    model_config = ConfigDict(extra="forbid")

    name: Literal["step_lr", "cosine", "none"] = "step_lr"
    step_size: int = Field(default=3, ge=1)
    gamma: float = Field(default=0.1, gt=0.0, le=1.0)
    warmup_iters: int = Field(default=0, ge=0)
    warmup_factor: float = Field(default=0.001, gt=0.0, le=1.0)


class TrainingConfig(BaseModel):
    """Training, validation, logging, and checkpointing configuration."""

    model_config = ConfigDict(extra="forbid")

    epochs: int = Field(default=1, ge=1)
    batch_size: int = Field(default=2, ge=1)
    eval_batch_size: int = Field(default=2, ge=1)
    num_workers: int = Field(default=0, ge=0)
    grad_clip_norm: float | None = Field(default=10.0, gt=0.0)
    use_amp: bool = False
    eval_every_n_epochs: int = Field(default=1, ge=1)
    log_every_n_steps: int = Field(default=10, ge=1)
    save_best_metric: Literal["AP", "AP50", "AP75"] = "AP"
    resume_from: Path | None = None

    @field_validator(
        "epochs",
        "batch_size",
        "eval_batch_size",
        "num_workers",
        "eval_every_n_epochs",
        "log_every_n_steps",
        mode="before",
    )
    @classmethod
    def _validate_ints(cls, value: Any, info: Any) -> int:
        return _reject_bool_int(value, field_name=str(info.field_name))


class DetectionExperimentConfig(BaseModel):
    """Top-level reproducible configuration for the Milestone 01 detection baseline."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str = Field(default="fasterrcnn_coco_baseline", min_length=1)
    output_dir: Path
    seed: int = Field(default=42, ge=0)
    deterministic: bool = True
    device: str = "auto"
    overwrite: bool = False
    dataset: DatasetConfig
    transforms: TransformConfig = Field(default_factory=TransformConfig)
    degradation: DegradationConfig = Field(default_factory=DegradationConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)

    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed(cls, value: Any) -> int:
        return _reject_bool_int(value, field_name="seed")


def load_detection_config(path: str | Path) -> DetectionExperimentConfig:
    """Load and validate a ``DetectionExperimentConfig`` from a YAML or JSON file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Detection experiment config not found: {cfg_path}")

    raw_text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() in (".yaml", ".yml"):
        raw = yaml.safe_load(raw_text)
    else:
        raw = json.loads(raw_text)

    if not isinstance(raw, dict):
        raise InvalidParameterError(
            f"Detection config '{cfg_path}' must define a top-level mapping."
        )
    return DetectionExperimentConfig.model_validate(raw)


def save_detection_config(
    config: DetectionExperimentConfig,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Serialize ``DetectionExperimentConfig`` to YAML or JSON atomically."""
    out_path = Path(path)
    payload = config.model_dump(mode="json")
    if out_path.suffix.lower() in (".yaml", ".yml"):
        content = yaml.safe_dump(payload, sort_keys=False)
    else:
        content = json.dumps(payload, indent=2) + "\n"
    return atomic_write_text(out_path, content, overwrite=overwrite)
