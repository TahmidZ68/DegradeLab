"""Schema, validation, and loading utilities for YAML degradation profiles."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from degradelab.core.base import InvalidParameterError, ProfileValidationError
from degradelab.core.config import CorruptionStepConfig, parse_random_param_spec
from degradelab.core.registry import CorruptionRegistry
from degradelab.core.registry import registry as default_registry

PRESETS_DIR: Path = Path(__file__).resolve().parent / "presets"

DEFAULT_APPROXIMATION_DISCLAIMER = (
    "Controlled synthetic approximation for robustness research; not a physically "
    "validated camera, sensor, or atmospheric simulation."
)


class DegradationProfile(BaseModel):
    """Validated degradation profile combining ordered corruption steps."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    version: str = "1.0"
    description: str = Field(min_length=1)
    use_case: str = Field(min_length=1)
    is_approximation: Literal[True] = True
    disclaimer: str = DEFAULT_APPROXIMATION_DISCLAIMER
    seed: int | None = Field(default=None, ge=0)
    tags: list[str] = Field(default_factory=list)
    pipeline: list[CorruptionStepConfig] = Field(min_length=1)

    @field_validator("seed", mode="before")
    @classmethod
    def _reject_bool_seed(cls, v: Any) -> int | None:
        if v is not None and (isinstance(v, bool) or not isinstance(v, int)):
            raise ValueError("seed must be a non-negative integer or None.")
        return v


def validate_step_against_registry(
    step: CorruptionStepConfig,
    *,
    registry: CorruptionRegistry = default_registry,
) -> None:
    """Validate a single ``CorruptionStepConfig`` against ``registry``."""
    corruption = registry.get(step.corruption)
    if step.schedule is not None and step.schedule != corruption.schedule_type:
        raise InvalidParameterError(
            f"Step '{step.corruption}' requested schedule '{step.schedule}', "
            f"but registered corruption uses '{corruption.schedule_type}'."
        )

    fixed_params: dict[str, Any] = {}
    random_specs: list[tuple[str, list[Any]]] = []
    for key, val in step.params.items():
        spec = parse_random_param_spec(val)
        if spec is None:
            fixed_params[key] = val
        else:
            random_specs.append((key, spec.boundary_values()))

    # Validate fixed parameter keys and values (and severity)
    if fixed_params or not random_specs:
        corruption.resolve_params(step.severity, overrides=fixed_params or None)

    # Validate every random parameter boundary/option against the corruption contract
    for key, test_values in random_specs:
        for candidate in test_values:
            merged = dict(fixed_params)
            merged[key] = candidate
            corruption.resolve_params(step.severity, overrides=merged)


def validate_profile(
    profile: DegradationProfile | dict[str, Any],
    *,
    registry: CorruptionRegistry = default_registry,
) -> DegradationProfile:
    """Validate profile schema, approximation labeling, and all referenced corruptions."""
    try:
        parsed = (
            profile
            if isinstance(profile, DegradationProfile)
            else DegradationProfile.model_validate(profile)
        )
    except ValidationError as exc:
        raise ProfileValidationError(f"Invalid degradation profile schema: {exc}") from exc

    for idx, step in enumerate(parsed.pipeline):
        try:
            validate_step_against_registry(step, registry=registry)
        except Exception as exc:
            raise ProfileValidationError(
                f"Invalid step {idx} ('{step.corruption}') in profile '{parsed.name}': {exc}"
            ) from exc

    return parsed


def list_profiles() -> list[str]:
    """Return sorted names of built-in YAML degradation profiles."""
    if not PRESETS_DIR.exists():
        return []
    return sorted(p.stem for p in PRESETS_DIR.glob("*.yaml") if p.is_file())


def load_profile(
    name_or_path: str | Path,
    *,
    registry: CorruptionRegistry = default_registry,
) -> DegradationProfile:
    """Load and validate a built-in preset by name or a custom YAML profile from path."""
    candidate = Path(name_or_path)
    is_explicit_file = candidate.suffix.lower() in (".yaml", ".yml") or candidate.exists()

    if is_explicit_file:
        if not candidate.exists():
            raise FileNotFoundError(f"Profile YAML file not found: {candidate}")
        target_path = candidate
    else:
        preset_path = PRESETS_DIR / f"{name_or_path}.yaml"
        if not preset_path.exists():
            available = ", ".join(list_profiles()) or "<none>"
            raise ProfileValidationError(
                f"Unknown profile '{name_or_path}'. Available built-in profiles: {available}."
            )
        target_path = preset_path

    try:
        raw = yaml.safe_load(target_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ProfileValidationError(
            f"Failed to parse profile YAML '{target_path}': {exc}"
        ) from exc

    if not isinstance(raw, dict):
        raise ProfileValidationError(
            f"Profile YAML '{target_path}' must define a mapping at the top level."
        )

    return validate_profile(raw, registry=registry)


def save_profile(
    profile: DegradationProfile,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Serialize a validated ``DegradationProfile`` to a YAML file."""
    out_path = Path(path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing profile file '{out_path}'.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = profile.model_dump(mode="json")
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out_path
