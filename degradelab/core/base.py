"""Core base classes, exceptions, and image normalization contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

import numpy as np

from degradelab.core.config import (
    CorruptionInfo,
    ProcessingMetadata,
    ScheduleType,
    SeveritySpec,
    TransformationRecord,
)
from degradelab.core.random import make_generator
from degradelab.version import __version__


class DegradeLabError(Exception):
    """Base exception for all DegradeLab errors."""


class InvalidImageError(DegradeLabError, ValueError):
    """Raised when an input image has an unsupported type, shape, or value range."""


class InvalidSeverityError(DegradeLabError, ValueError):
    """Raised when a severity level is outside the valid 1..5 integer range."""


class InvalidParameterError(DegradeLabError, ValueError):
    """Raised when corruption parameters fail validation."""


class UnknownCorruptionError(DegradeLabError, KeyError):
    """Raised when looking up an unregistered corruption name."""


class DuplicateCorruptionError(DegradeLabError, ValueError):
    """Raised when attempting to register a duplicate corruption without overwrite."""


class PipelineExecutionError(DegradeLabError):
    """Raised when a pipeline step fails during validation or execution."""


class ProfileValidationError(DegradeLabError, ValueError):
    """Raised when a degradation profile fails schema or registry validation."""


class OptionalDependencyError(DegradeLabError, ImportError):
    """Raised when an optional integration dependency (e.g. PyTorch) is missing."""


class EvaluationError(DegradeLabError):
    """Raised when model evaluation encounters invalid datasets, labels, or outputs."""


@dataclass(frozen=True)
class ImageFormatInfo:
    """Captures input image format metadata so outputs preserve original conventions."""

    original_shape: tuple[int, ...]
    original_dtype: np.dtype[Any]
    has_singleton_channel: bool
    alpha_channel: np.ndarray | None


@dataclass(frozen=True)
class CorruptionResult:
    """Result returned by ``apply_with_metadata`` containing image and provenance."""

    image: np.ndarray
    metadata: ProcessingMetadata


def validate_severity(severity: int) -> int:
    """Validate that ``severity`` is an integer in ``[1, 5]`` (rejecting ``bool``)."""
    if isinstance(severity, bool) or not isinstance(severity, int):
        raise InvalidSeverityError(
            f"Severity must be an integer between 1 and 5, got {type(severity).__name__}."
        )
    if severity < 1 or severity > 5:
        raise InvalidSeverityError(f"Severity must be between 1 and 5, got {severity}.")
    return severity


def validate_and_normalize_image(image: np.ndarray) -> tuple[np.ndarray, ImageFormatInfo]:
    """Validate an input NumPy image and normalize it to float32 in ``[0.0, 1.0]``.

    Supported shapes:
        - ``(H, W)`` grayscale
        - ``(H, W, 1)`` single-channel grayscale
        - ``(H, W, 3)`` RGB
        - ``(H, W, 4)`` RGBA (alpha channel preserved untouched across degradations)

    Supported dtypes:
        - ``uint8`` in ``[0, 255]``
        - ``uint16`` in ``[0, 65535]``
        - ``float32`` / ``float64`` in ``[0.0, 1.0]``
    """
    if not isinstance(image, np.ndarray):
        raise InvalidImageError(f"Expected numpy.ndarray, got {type(image).__name__}.")
    if image.size == 0:
        raise InvalidImageError("Input image is empty.")
    if image.ndim not in (2, 3):
        raise InvalidImageError(
            f"Expected 2D (H, W) or 3D (H, W, C) image, got shape {image.shape}."
        )
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise InvalidImageError(f"Image height and width must be >= 1, got {image.shape}.")

    original_shape = tuple(int(dim) for dim in image.shape)
    original_dtype = image.dtype

    if np.issubdtype(original_dtype, np.floating):
        if not np.all(np.isfinite(image)):
            raise InvalidImageError("Floating-point image contains NaN or Inf values.")
        min_val = float(np.min(image))
        max_val = float(np.max(image))
        if min_val < -1e-5 or max_val > 1.0 + 1e-5:
            raise InvalidImageError(
                "Floating-point images must be normalized in [0.0, 1.0]; "
                f"found range [{min_val:.4g}, {max_val:.4g}]."
            )
        normalized = np.clip(image.astype(np.float32, copy=True), 0.0, 1.0)
    elif original_dtype == np.uint8:
        normalized = image.astype(np.float32) / 255.0
    elif original_dtype == np.uint16:
        normalized = image.astype(np.float32) / 65535.0
    else:
        raise InvalidImageError(
            f"Unsupported image dtype '{original_dtype}'. "
            "Supported dtypes: uint8, uint16, float32, float64."
        )

    has_singleton_channel = False
    alpha_channel: np.ndarray | None = None

    if normalized.ndim == 3:
        channels = normalized.shape[2]
        if channels == 1:
            has_singleton_channel = True
            normalized = normalized[:, :, 0]
        elif channels == 3:
            pass
        elif channels == 4:
            alpha_channel = normalized[:, :, 3].copy()
            normalized = normalized[:, :, :3]
        else:
            raise InvalidImageError(
                f"Unsupported channel count {channels}. Expected 1, 3 (RGB), or 4 (RGBA)."
            )

    return np.ascontiguousarray(normalized, dtype=np.float32), ImageFormatInfo(
        original_shape=original_shape,
        original_dtype=original_dtype,
        has_singleton_channel=has_singleton_channel,
        alpha_channel=alpha_channel,
    )


def restore_image_format(array: np.ndarray, info: ImageFormatInfo) -> np.ndarray:
    """Restore degraded float32 ``[0.0, 1.0]`` array back to the original dtype and layout."""
    clipped = np.clip(np.asarray(array, dtype=np.float32), 0.0, 1.0)

    if info.has_singleton_channel and clipped.ndim == 2:
        clipped = clipped[:, :, np.newaxis]
    elif info.alpha_channel is not None:
        if clipped.ndim == 2:
            clipped = np.repeat(clipped[:, :, np.newaxis], 3, axis=2)
        if info.alpha_channel.shape[:2] != clipped.shape[:2]:
            # Spatial transforms could alter resolution; resize alpha cleanly if needed.
            import cv2

            resized_alpha = cv2.resize(
                info.alpha_channel,
                (clipped.shape[1], clipped.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            alpha = resized_alpha[:, :, np.newaxis]
        else:
            alpha = info.alpha_channel[:, :, np.newaxis]
        clipped = np.concatenate([clipped, alpha], axis=2)

    if info.original_dtype == np.uint8:
        return np.rint(clipped * 255.0).astype(np.uint8)
    if info.original_dtype == np.uint16:
        return np.rint(clipped * 65535.0).astype(np.uint16)
    if info.original_dtype == np.float64:
        return clipped.astype(np.float64)
    return clipped.astype(np.float32)


class BaseCorruption(ABC):
    """Abstract base class for all DegradeLab image corruptions.

    Subclasses operate on canonical ``float32`` arrays in ``[0.0, 1.0]`` with shape
    ``(H, W)`` (grayscale) or ``(H, W, 3)`` (RGB) and must rely exclusively on the
    provided ``numpy.random.Generator`` for stochasticity.
    """

    name: str = ""
    category: str = ""
    description: str = ""
    schedule_type: ScheduleType = "degradelab"
    supports_grayscale: bool = True
    supports_rgb: bool = True
    transforms_alpha: bool = False
    deterministic: bool = True
    reference: str | None = None

    @abstractmethod
    def severity_schedule(self) -> dict[int, SeveritySpec]:
        """Return parameter specifications mapped to severity levels 1 through 5."""

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Validate and normalize resolved parameters before execution.

        Subclasses should override this to enforce parameter bounds and types,
        raising ``InvalidParameterError`` on invalid values.
        """
        return dict(params)

    @abstractmethod
    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Apply the corruption to a normalized float32 image in ``[0.0, 1.0]``."""

    def resolve_params(
        self,
        severity: int = 3,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve parameters for ``severity`` merged with optional overrides."""
        sev = validate_severity(severity)
        schedule = self.severity_schedule()
        if sev not in schedule:
            raise InvalidSeverityError(
                f"Corruption '{self.name}' does not define severity level {sev}."
            )
        merged = dict(schedule[sev].params)
        if overrides:
            allowed_keys = set(merged.keys())
            unknown_keys = set(overrides.keys()) - allowed_keys
            if unknown_keys:
                raise InvalidParameterError(
                    f"Unknown parameter(s) {sorted(unknown_keys)} for corruption '{self.name}'. "
                    f"Allowed parameters: {sorted(allowed_keys)}."
                )
            merged.update(overrides)
        return self.validate_params(merged)

    def _apply_with_optional_alpha(
        self,
        image: np.ndarray,
        alpha: np.ndarray | None,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Apply corruption to ``image`` and jointly warp ``alpha`` when ``transforms_alpha``."""
        if alpha is None or not self.transforms_alpha:
            return self._apply(image, params, rng), alpha

        rgb = np.repeat(image[:, :, np.newaxis], 3, axis=2) if image.ndim == 2 else image
        rgba = np.concatenate([rgb, alpha[:, :, np.newaxis]], axis=2)
        warped_rgba = self._apply(rgba, params, rng)
        if warped_rgba.ndim != 3 or warped_rgba.shape[2] != 4:
            raise InvalidImageError(
                f"Corruption '{self.name}' with transforms_alpha=True returned invalid "
                f"RGBA shape {warped_rgba.shape}."
            )
        warped_color = warped_rgba[:, :, :3] if image.ndim == 3 else warped_rgba[:, :, 0]
        warped_alpha = np.clip(warped_rgba[:, :, 3], 0.0, 1.0).astype(np.float32, copy=False)
        return warped_color, warped_alpha

    def info(self) -> CorruptionInfo:
        """Return structured metadata describing this corruption and its severities."""
        schedule = self.severity_schedule()
        return CorruptionInfo(
            name=self.name,
            category=self.category,
            description=self.description,
            schedule_type=self.schedule_type,
            severity_specs=schedule,
            supports_grayscale=self.supports_grayscale,
            supports_rgb=self.supports_rgb,
            deterministic=self.deterministic,
            reference=self.reference,
        )

    def apply_with_metadata(
        self,
        image: np.ndarray,
        severity: int = 3,
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        params: dict[str, Any] | None = None,
        image_id: str | None = None,
        step_index: int = 0,
    ) -> CorruptionResult:
        """Apply the corruption and return both the output image and provenance metadata."""
        sev = validate_severity(severity)
        norm_image, format_info = validate_and_normalize_image(image)

        if norm_image.ndim == 2 and not self.supports_grayscale:
            raise InvalidImageError(
                f"Corruption '{self.name}' does not support grayscale images."
            )
        if norm_image.ndim == 3 and not self.supports_rgb:
            raise InvalidImageError(f"Corruption '{self.name}' does not support RGB images.")

        resolved_params = self.resolve_params(sev, overrides=params)

        if rng is not None and seed is not None:
            raise InvalidParameterError("Specify either 'seed' or 'rng', not both.")
        if rng is None:
            active_rng, realized_seed = make_generator(seed)
        else:
            active_rng = rng
            realized_seed = 0 if seed is None else int(seed)

        degraded, updated_alpha = self._apply_with_optional_alpha(
            norm_image.copy(),
            format_info.alpha_channel,
            resolved_params,
            active_rng,
        )
        updated_format = replace(format_info, alpha_channel=updated_alpha)
        restored = restore_image_format(degraded, updated_format)

        record = TransformationRecord(
            step_index=step_index,
            corruption=self.name,
            category=self.category,
            severity=sev,
            params=resolved_params,
            seed=realized_seed,
            schedule_type=self.schedule_type,
        )
        metadata = ProcessingMetadata(
            image_id=image_id,
            original_shape=format_info.original_shape,
            original_dtype=str(format_info.original_dtype),
            output_shape=tuple(int(dim) for dim in restored.shape),
            output_dtype=str(restored.dtype),
            base_seed=realized_seed,
            image_seed=realized_seed,
            library_version=__version__,
            timestamp_utc=datetime.now(UTC).isoformat(),
            transformations=[record],
        )
        return CorruptionResult(image=restored, metadata=metadata)

    def apply(
        self,
        image: np.ndarray,
        severity: int = 3,
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        params: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Apply the corruption and return the degraded image array."""
        return self.apply_with_metadata(
            image,
            severity=severity,
            seed=seed,
            rng=rng,
            params=params,
        ).image

    def __call__(
        self,
        image: np.ndarray,
        severity: int = 3,
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        params: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Callable alias for :meth:`apply`."""
        return self.apply(image, severity=severity, seed=seed, rng=rng, params=params)
