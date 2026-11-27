"""Composable, reproducible degradation pipeline engine."""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from degradelab.core.base import (
    CorruptionResult,
    DegradeLabError,
    InvalidImageError,
    InvalidParameterError,
    PipelineExecutionError,
    restore_image_format,
    validate_and_normalize_image,
)
from degradelab.core.config import (
    CorruptionStepConfig,
    PipelineConfig,
    ProcessingMetadata,
    TransformationRecord,
    parse_random_param_spec,
)
from degradelab.core.random import SeedManager, derive_seed, make_generator
from degradelab.core.registry import CorruptionRegistry
from degradelab.core.registry import registry as default_registry
from degradelab.profiles.schema import (
    DegradationProfile,
    load_profile,
    validate_step_against_registry,
)
from degradelab.version import __version__

StepInput = CorruptionStepConfig | dict[str, Any] | tuple[str, int]


def _coerce_step(item: StepInput) -> CorruptionStepConfig:
    if isinstance(item, CorruptionStepConfig):
        return item.model_copy(deep=True)
    if isinstance(item, tuple):
        if len(item) != 2:
            raise InvalidParameterError(
                f"Tuple step shorthand must be (corruption_name, severity), got {item!r}."
            )
        return CorruptionStepConfig(corruption=item[0], severity=item[1])
    if isinstance(item, dict):
        return CorruptionStepConfig.model_validate(item)
    raise InvalidParameterError(f"Unsupported pipeline step specification: {item!r}.")


class DegradationPipeline:
    """Ordered, reproducible composition of registered image degradations.

    Normalizes input images once on entry, executes enabled steps sequentially in
    canonical ``float32`` ``[0.0, 1.0]`` precision with isolated deterministic RNGs,
    and restores original dtype/channel layout once on exit.
    """

    def __init__(
        self,
        steps: Sequence[StepInput] | None = None,
        *,
        profile: DegradationProfile | str | Path | None = None,
        seed: int | None = None,
        name: str | None = None,
        description: str = "",
        metadata: dict[str, Any] | None = None,
        registry: CorruptionRegistry | None = None,
    ) -> None:
        if steps is not None and profile is not None:
            raise InvalidParameterError(
                "Specify either 'steps' or 'profile' when constructing DegradationPipeline, "
                "not both."
            )
        if seed is not None and (isinstance(seed, bool) or seed < 0):
            raise InvalidParameterError(
                f"seed must be a non-negative integer or None, got {seed!r}."
            )

        self._registry: CorruptionRegistry = default_registry if registry is None else registry
        self._metadata: dict[str, Any] = dict(metadata) if metadata else {}

        if profile is not None:
            loaded_profile = (
                profile
                if isinstance(profile, DegradationProfile)
                else load_profile(profile, registry=self._registry)
            )
            self._steps: list[CorruptionStepConfig] = [
                step.model_copy(deep=True) for step in loaded_profile.pipeline
            ]
            self.name: str | None = name if name is not None else loaded_profile.name
            self.description: str = description or loaded_profile.description
            self.seed: int | None = seed if seed is not None else loaded_profile.seed
            self._metadata.setdefault("profile_version", loaded_profile.version)
            self._metadata.setdefault("use_case", loaded_profile.use_case)
            self._metadata.setdefault("is_approximation", loaded_profile.is_approximation)
            self._metadata.setdefault("disclaimer", loaded_profile.disclaimer)
        else:
            self._steps = [_coerce_step(item) for item in (steps or [])]
            self.name = name
            self.description = description
            self.seed = seed

        self.validate()

    @property
    def steps(self) -> tuple[CorruptionStepConfig, ...]:
        """Return an immutable view of configured pipeline steps."""
        return tuple(step.model_copy(deep=True) for step in self._steps)

    def validate(self) -> None:
        """Validate every configured step against the active corruption registry."""
        for idx, step in enumerate(self._steps):
            try:
                validate_step_against_registry(step, registry=self._registry)
            except DegradeLabError:
                raise
            except Exception as exc:
                raise PipelineExecutionError(
                    f"Pipeline validation failed at step {idx} ('{step.corruption}'): {exc}"
                ) from exc

    def add_step(
        self,
        corruption: str,
        severity: int = 3,
        *,
        params: dict[str, Any] | None = None,
        enabled: bool = True,
    ) -> DegradationPipeline:
        """Return a new ``DegradationPipeline`` with an additional step appended."""
        new_step = CorruptionStepConfig(
            corruption=corruption,
            severity=severity,
            params=params or {},
            enabled=enabled,
        )
        return DegradationPipeline(
            steps=[*self._steps, new_step],
            seed=self.seed,
            name=self.name,
            description=self.description,
            metadata=self._metadata,
            registry=self._registry,
        )

    def compose(self, other: DegradationPipeline) -> DegradationPipeline:
        """Return a new ``DegradationPipeline`` executing ``self`` followed by ``other``."""
        if not isinstance(other, DegradationPipeline):
            raise TypeError(f"Expected DegradationPipeline, got {type(other).__name__}.")
        combined_name = (
            f"{self.name}+{other.name}"
            if self.name and other.name
            else (self.name or other.name)
        )
        return DegradationPipeline(
            steps=[*self._steps, *other._steps],
            seed=self.seed if self.seed is not None else other.seed,
            name=combined_name,
            description=self.description or other.description,
            metadata={**self._metadata, **other._metadata},
            registry=self._registry,
        )

    def __or__(self, other: DegradationPipeline) -> DegradationPipeline:
        """Operator alias ``p1 | p2`` for :meth:`compose`."""
        return self.compose(other)

    def __len__(self) -> int:
        return len(self._steps)

    def to_config(self) -> PipelineConfig:
        """Export this pipeline as a serializable ``PipelineConfig``."""
        return PipelineConfig(
            name=self.name,
            description=self.description,
            seed=self.seed,
            steps=[step.model_copy(deep=True) for step in self._steps],
            metadata=dict(self._metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize pipeline configuration to a plain JSON-safe dictionary."""
        return self.to_config().model_dump(mode="json")

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize pipeline configuration to JSON."""
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    def to_yaml(self) -> str:
        """Serialize pipeline configuration to YAML."""
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Save pipeline configuration to a JSON or YAML file."""
        out_path = Path(path)
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing pipeline file '{out_path}'.")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        content = (
            self.to_yaml()
            if out_path.suffix.lower() in (".yaml", ".yml")
            else self.to_json()
        )
        out_path.write_text(content, encoding="utf-8")
        return out_path

    @classmethod
    def from_config(
        cls,
        config: PipelineConfig | dict[str, Any],
        *,
        registry: CorruptionRegistry | None = None,
    ) -> DegradationPipeline:
        """Reconstruct a ``DegradationPipeline`` from a ``PipelineConfig`` or dict."""
        parsed = (
            config
            if isinstance(config, PipelineConfig)
            else PipelineConfig.model_validate(config)
        )
        return cls(
            steps=parsed.steps,
            seed=parsed.seed,
            name=parsed.name,
            description=parsed.description,
            metadata=parsed.metadata,
            registry=registry,
        )

    @classmethod
    def from_json(
        cls,
        payload: str,
        *,
        registry: CorruptionRegistry | None = None,
    ) -> DegradationPipeline:
        """Reconstruct a ``DegradationPipeline`` from a JSON string."""
        return cls.from_config(json.loads(payload), registry=registry)

    @classmethod
    def from_yaml(
        cls,
        payload: str,
        *,
        registry: CorruptionRegistry | None = None,
    ) -> DegradationPipeline:
        """Reconstruct a ``DegradationPipeline`` from a YAML string."""
        raw = yaml.safe_load(payload)
        if not isinstance(raw, dict):
            raise InvalidParameterError("Pipeline YAML must define a top-level mapping.")
        return cls.from_config(raw, registry=registry)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        registry: CorruptionRegistry | None = None,
    ) -> DegradationPipeline:
        """Load a ``DegradationPipeline`` from a JSON or YAML file."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Pipeline configuration file not found: {in_path}")
        text = in_path.read_text(encoding="utf-8")
        if in_path.suffix.lower() in (".yaml", ".yml"):
            return cls.from_yaml(text, registry=registry)
        return cls.from_json(text, registry=registry)

    def _resolve_step_params(
        self,
        step: CorruptionStepConfig,
        step_seed: int,
    ) -> dict[str, Any]:
        corruption = self._registry.get(step.corruption)
        overrides: dict[str, Any] = {}
        has_random = any(parse_random_param_spec(v) is not None for v in step.params.values())
        param_rng = (
            make_generator(derive_seed(step_seed, "params"))[0] if has_random else None
        )

        for key in sorted(step.params.keys()):
            val = step.params[key]
            spec = parse_random_param_spec(val)
            if spec is not None:
                assert param_rng is not None
                overrides[key] = spec.sample(param_rng)
            else:
                overrides[key] = val

        return corruption.resolve_params(step.severity, overrides=overrides or None)

    def _execute_normalized(
        self,
        image: np.ndarray,
        *,
        seed_manager: SeedManager,
        image_id: str | None,
    ) -> CorruptionResult:
        start_ns = time.perf_counter_ns()
        norm_image, format_info = validate_and_normalize_image(image)
        effective_image_id = image_id if image_id is not None else "default"
        image_seed = seed_manager.seed_for_image(effective_image_id)

        enabled_steps = [step for step in self._steps if step.enabled]
        corruptions = [self._registry.get(step.corruption) for step in enabled_steps]

        # Pre-flight channel compatibility check across all enabled steps
        for corr in corruptions:
            if norm_image.ndim == 2 and not corr.supports_grayscale:
                raise InvalidImageError(
                    f"Corruption '{corr.name}' in pipeline does not support grayscale images."
                )
            if norm_image.ndim == 3 and not corr.supports_rgb:
                raise InvalidImageError(
                    f"Corruption '{corr.name}' in pipeline does not support RGB images."
                )

        current = norm_image.copy()
        current_alpha = format_info.alpha_channel
        records: list[TransformationRecord] = []

        for step_index, (step, corr) in enumerate(zip(enabled_steps, corruptions, strict=True)):
            step_rng, step_seed = seed_manager.generator_for_step(
                step_index,
                step.corruption,
                image_id=effective_image_id,
            )
            try:
                resolved_params = self._resolve_step_params(step, step_seed)
                current, current_alpha = corr._apply_with_optional_alpha(
                    current.copy(),
                    current_alpha,
                    resolved_params,
                    step_rng,
                )
                current = np.clip(np.asarray(current, dtype=np.float32), 0.0, 1.0)
            except DegradeLabError:
                raise
            except Exception as exc:
                raise PipelineExecutionError(
                    f"Step {step_index} ('{step.corruption}', severity={step.severity}) "
                    f"failed: {exc}"
                ) from exc

            records.append(
                TransformationRecord(
                    step_index=step_index,
                    corruption=corr.name,
                    category=corr.category,
                    severity=step.severity,
                    params=resolved_params,
                    seed=step_seed,
                    schedule_type=corr.schedule_type,
                )
            )

        restored = restore_image_format(
            current,
            replace(format_info, alpha_channel=current_alpha),
        )
        duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        notes: list[str] = []
        if not enabled_steps:
            notes.append("Empty pipeline: no enabled transformations applied.")
        if self._metadata.get("is_approximation"):
            notes.append(
                str(
                    self._metadata.get(
                        "disclaimer",
                        "Controlled synthetic approximation; not physically validated.",
                    )
                )
            )

        metadata = ProcessingMetadata(
            image_id=image_id,
            original_shape=format_info.original_shape,
            original_dtype=str(format_info.original_dtype),
            output_shape=tuple(int(dim) for dim in restored.shape),
            output_dtype=str(restored.dtype),
            base_seed=seed_manager.base_seed,
            image_seed=image_seed,
            library_version=__version__,
            timestamp_utc=datetime.now(UTC).isoformat(),
            pipeline_name=self.name,
            pipeline_config=self.to_dict(),
            transformations=records,
            execution_info={
                "execution_mode": "sequential",
                "duration_ms": round(duration_ms, 3),
                "num_steps_configured": len(self._steps),
                "num_steps_applied": len(records),
                "python_version": platform.python_version(),
                "platform": platform.platform(),
            },
            notes=notes,
        )
        return CorruptionResult(image=restored, metadata=metadata)

    def apply_with_metadata(
        self,
        image: np.ndarray,
        *,
        seed: int | None = None,
        image_id: str | None = None,
    ) -> CorruptionResult:
        """Apply all enabled pipeline steps sequentially and return image + provenance."""
        active_seed = seed if seed is not None else self.seed
        seed_manager = SeedManager.create(active_seed)
        return self._execute_normalized(image, seed_manager=seed_manager, image_id=image_id)

    def apply(
        self,
        image: np.ndarray,
        *,
        seed: int | None = None,
        image_id: str | None = None,
    ) -> np.ndarray:
        """Apply all enabled pipeline steps sequentially and return the degraded image."""
        return self.apply_with_metadata(image, seed=seed, image_id=image_id).image

    def apply_batch(
        self,
        images: Sequence[np.ndarray],
        *,
        image_ids: Sequence[str] | None = None,
        seed: int | None = None,
    ) -> list[CorruptionResult]:
        """Process a sequence of images sequentially with independent per-image seeds.

        Args:
            images: Sequence of NumPy image arrays.
            image_ids: Optional identifiers matching ``len(images)``. When omitted,
                deterministic positional identifiers ``item_00000``, ``item_00001``, ...
                are assigned so each image receives an independent deterministic RNG stream.
            seed: Optional base seed override for the entire batch.
        """
        if image_ids is not None and len(image_ids) != len(images):
            raise InvalidParameterError(
                f"image_ids length ({len(image_ids)}) must match images length ({len(images)})."
            )
        active_seed = seed if seed is not None else self.seed
        seed_manager = SeedManager.create(active_seed)

        results: list[CorruptionResult] = []
        for idx, image in enumerate(images):
            img_id = image_ids[idx] if image_ids is not None else f"item_{idx:05d}"
            results.append(
                self._execute_normalized(
                    image,
                    seed_manager=seed_manager,
                    image_id=img_id,
                )
            )
        return results

    def __call__(
        self,
        image: np.ndarray,
        *,
        seed: int | None = None,
        image_id: str | None = None,
    ) -> np.ndarray:
        """Callable alias for :meth:`apply`."""
        return self.apply(image, seed=seed, image_id=image_id)
