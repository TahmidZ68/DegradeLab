"""Pydantic configuration and provenance metadata schemas for DegradeLab."""

from __future__ import annotations

from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ScheduleType = Literal[
    "degradelab",
    "benchmark_imagenet_c",
    "benchmark_cifar_c",
    "experimental",
]


def _validate_severity_value(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Severity must be an integer between 1 and 5, got {type(value).__name__}."
        )
    if value < 1 or value > 5:
        raise ValueError(f"Severity must be between 1 and 5, got {value}.")
    return value


class UniformParamSpec(BaseModel):
    """Continuous uniform parameter distribution ``[low, high]``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    distribution: Literal["uniform"] = "uniform"
    low: float
    high: float

    @model_validator(mode="after")
    def _check_bounds(self) -> UniformParamSpec:
        if not (np.isfinite(self.low) and np.isfinite(self.high)):
            raise ValueError("Uniform bounds 'low' and 'high' must be finite.")
        if self.low > self.high:
            raise ValueError(f"Uniform 'low' ({self.low}) must be <= 'high' ({self.high}).")
        return self

    def sample(self, rng: np.random.Generator) -> float:
        """Draw a deterministic float sample from ``[low, high]``."""
        if self.low == self.high:
            return float(self.low)
        return float(rng.uniform(self.low, self.high))

    def boundary_values(self) -> list[float]:
        """Return boundary values for static parameter-range validation."""
        return [float(self.low), float(self.high)]


class RandIntParamSpec(BaseModel):
    """Discrete uniform integer distribution over ``range(low, high + 1, step)``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    distribution: Literal["randint"] = "randint"
    low: int
    high: int
    step: int = Field(default=1, ge=1)

    @field_validator("low", "high", "step", mode="before")
    @classmethod
    def _reject_bool(cls, v: Any) -> int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"RandInt bounds and step must be integers, got {type(v).__name__}.")
        return v

    @model_validator(mode="after")
    def _check_bounds(self) -> RandIntParamSpec:
        if self.low > self.high:
            raise ValueError(f"RandInt 'low' ({self.low}) must be <= 'high' ({self.high}).")
        return self

    def sample(self, rng: np.random.Generator) -> int:
        """Draw a deterministic integer sample from ``[low, high]`` with ``step``."""
        count = ((self.high - self.low) // self.step) + 1
        idx = int(rng.integers(0, count))
        return int(self.low + idx * self.step)

    def boundary_values(self) -> list[int]:
        """Return minimum and maximum realizable integer values for validation."""
        max_valid = self.low + ((self.high - self.low) // self.step) * self.step
        return [int(self.low), int(max_valid)]


class ChoiceParamSpec(BaseModel):
    """Discrete uniform choice from a non-empty list of allowed options."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    distribution: Literal["choice"] = "choice"
    options: list[Any] = Field(min_length=1)

    def sample(self, rng: np.random.Generator) -> Any:
        """Draw a deterministic element from ``options``."""
        idx = int(rng.integers(0, len(self.options)))
        return self.options[idx]

    def boundary_values(self) -> list[Any]:
        """Return all options for validation."""
        return list(self.options)


RandomParamSpec = Annotated[
    UniformParamSpec | RandIntParamSpec | ChoiceParamSpec,
    Field(discriminator="distribution"),
]


def parse_random_param_spec(
    value: Any,
) -> UniformParamSpec | RandIntParamSpec | ChoiceParamSpec | None:
    """Parse ``value`` as a ``RandomParamSpec`` if it is a distribution dict, else ``None``."""
    if isinstance(value, (UniformParamSpec, RandIntParamSpec, ChoiceParamSpec)):
        return value
    if isinstance(value, dict) and "distribution" in value:
        dist = value["distribution"]
        if dist == "uniform":
            return UniformParamSpec.model_validate(value)
        if dist == "randint":
            return RandIntParamSpec.model_validate(value)
        if dist == "choice":
            return ChoiceParamSpec.model_validate(value)
        raise ValueError(
            f"Unsupported random parameter distribution {dist!r}. "
            "Supported: 'uniform', 'randint', 'choice'."
        )
    return None


class SeveritySpec(BaseModel):
    """Specification and calibration details for a single severity level (1-5)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    level: int = Field(ge=1, le=5)
    params: dict[str, Any] = Field(default_factory=dict)
    calibration_note: str
    measurable_target: str | None = None

    @field_validator("level", mode="before")
    @classmethod
    def _check_level(cls, v: Any) -> int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("Severity level must be an integer between 1 and 5.")
        return v


class CorruptionInfo(BaseModel):
    """Descriptive metadata for a registered corruption."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    category: str
    description: str
    schedule_type: ScheduleType = "degradelab"
    severity_specs: dict[int, SeveritySpec]
    supports_grayscale: bool = True
    supports_rgb: bool = True
    deterministic: bool = True
    reference: str | None = None


class CorruptionStepConfig(BaseModel):
    """Configuration for a single corruption step inside a pipeline or profile."""

    model_config = ConfigDict(extra="forbid")

    corruption: str = Field(min_length=1)
    severity: int = Field(default=3, ge=1, le=5)
    params: dict[str, Any] = Field(default_factory=dict)
    schedule: ScheduleType | None = None
    enabled: bool = True

    @field_validator("severity", mode="before")
    @classmethod
    def _check_severity(cls, v: Any) -> int:
        return _validate_severity_value(v)

    @field_validator("params", mode="before")
    @classmethod
    def _validate_param_specs(cls, v: Any) -> dict[str, Any]:
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise ValueError("params must be a dictionary.")
        validated: dict[str, Any] = {}
        for key, val in v.items():
            spec = parse_random_param_spec(val)
            validated[str(key)] = spec.model_dump() if spec is not None else val
        return validated


class PipelineConfig(BaseModel):
    """Serializable configuration for a composed ``DegradationPipeline``."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    description: str = ""
    seed: int | None = Field(default=None, ge=0)
    steps: list[CorruptionStepConfig] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("seed", mode="before")
    @classmethod
    def _reject_bool_seed(cls, v: Any) -> int | None:
        if v is not None and (isinstance(v, bool) or not isinstance(v, int)):
            raise ValueError("seed must be a non-negative integer or None.")
        return v


class TransformationRecord(BaseModel):
    """Provenance record for a single applied corruption transformation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step_index: int = Field(ge=0)
    corruption: str
    category: str
    severity: int = Field(ge=1, le=5)
    params: dict[str, Any] = Field(default_factory=dict)
    seed: int = Field(ge=0)
    schedule_type: ScheduleType = "degradelab"


class ProcessingMetadata(BaseModel):
    """Full reproducibility provenance for a processed image."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image_id: str | None = None
    original_shape: tuple[int, ...]
    original_dtype: str
    output_shape: tuple[int, ...]
    output_dtype: str
    base_seed: int = Field(ge=0)
    image_seed: int | None = Field(default=None, ge=0)
    library_version: str
    timestamp_utc: str
    pipeline_name: str | None = None
    pipeline_config: dict[str, Any] | None = None
    transformations: list[TransformationRecord] = Field(default_factory=list)
    execution_info: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
