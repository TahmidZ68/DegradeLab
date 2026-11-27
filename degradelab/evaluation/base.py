"""Task-agnostic evaluation contracts, dataset indexing, and shared preprocessing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from degradelab.core.base import EvaluationError
from degradelab.datasets.processor import discover_dataset_files
from degradelab.utils.io import load_image

TaskType = Literal["classification", "detection", "segmentation", "restoration"]

_INTERP_MAP: dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
}


class PreprocessingConfig(BaseModel):
    """Deterministic image preprocessing applied identically to clean and corrupted images."""

    model_config = ConfigDict(extra="forbid")

    target_size: tuple[int, int] | None = None  # (height, width)
    resize_mode: Literal["resize", "center_crop"] = "resize"
    interpolation: Literal["bilinear", "bicubic", "nearest"] = "bilinear"
    color_mode: Literal["rgb", "grayscale"] = "rgb"
    rescale_01: bool = True
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None
    channel_order: Literal["CHW", "HWC"] = "CHW"

    @field_validator("target_size")
    @classmethod
    def _validate_target_size(cls, v: tuple[int, int] | None) -> tuple[int, int] | None:
        if v is not None and (v[0] < 1 or v[1] < 1):
            raise ValueError(f"target_size dimensions must be >= 1, got {v}.")
        return v

    @model_validator(mode="after")
    def _validate_normalization(self) -> PreprocessingConfig:
        expected_channels = 3 if self.color_mode == "rgb" else 1
        if self.mean is not None:
            if len(self.mean) not in (1, expected_channels):
                raise ValueError(
                    f"mean length ({len(self.mean)}) must be 1 or {expected_channels} "
                    f"for color_mode='{self.color_mode}'."
                )
            if not all(np.isfinite(m) for m in self.mean):
                raise ValueError("mean values must be finite.")
        if self.std is not None:
            if len(self.std) not in (1, expected_channels):
                raise ValueError(
                    f"std length ({len(self.std)}) must be 1 or {expected_channels} "
                    f"for color_mode='{self.color_mode}'."
                )
            if not all(np.isfinite(s) and s > 0.0 for s in self.std):
                raise ValueError("std values must be finite and strictly positive.")
        if (self.mean is None) != (self.std is None):
            raise ValueError("Specify both 'mean' and 'std', or neither.")
        return self


def preprocess_image(image: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    """Apply ``PreprocessingConfig`` deterministically to a single image array.

    Input may be ``uint8`` ``[0, 255]`` or ``float32``/``float64`` ``[0.0, 1.0]``.
    Output is contiguous ``float32`` in ``CHW`` or ``HWC`` layout.
    """
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise EvaluationError(f"Expected 2D or 3D image, got shape {arr.shape}.")

    # Normalize to float32 [0, 1] before geometric resizing
    f_arr: np.ndarray
    if np.issubdtype(arr.dtype, np.floating):
        f_arr = np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)
    elif arr.dtype == np.uint8:
        f_arr = arr.astype(np.float32) / (255.0 if config.rescale_01 else 1.0)
    elif arr.dtype == np.uint16:
        f_arr = arr.astype(np.float32) / (65535.0 if config.rescale_01 else 1.0)
    else:
        raise EvaluationError(f"Unsupported image dtype '{arr.dtype}' during preprocessing.")

    # Align channel count to configured color_mode
    if config.color_mode == "rgb":
        if f_arr.ndim == 2:
            f_arr = np.repeat(f_arr[:, :, np.newaxis], 3, axis=2)
        elif f_arr.shape[2] == 1:
            f_arr = np.repeat(f_arr, 3, axis=2)
        elif f_arr.shape[2] == 4:
            f_arr = f_arr[:, :, :3]
        elif f_arr.shape[2] != 3:
            raise EvaluationError(f"Unsupported channel count {f_arr.shape[2]} for RGB mode.")
    else:
        if f_arr.ndim == 3:
            if f_arr.shape[2] == 1:
                f_arr = f_arr[:, :, 0]
            elif f_arr.shape[2] in (3, 4):
                f_arr = cv2.cvtColor(f_arr[:, :, :3], cv2.COLOR_RGB2GRAY)
            else:
                raise EvaluationError(
                    f"Unsupported channel count {f_arr.shape[2]} for grayscale mode."
                )

    # Spatial resizing / center cropping
    if config.target_size is not None:
        target_h, target_w = config.target_size
        src_h, src_w = f_arr.shape[:2]
        interp = _INTERP_MAP[config.interpolation]
        if config.resize_mode == "resize":
            if (src_h, src_w) != (target_h, target_w):
                f_arr = cv2.resize(f_arr, (target_w, target_h), interpolation=interp)
        else:
            scale = max(target_h / src_h, target_w / src_w)
            resized_h = max(target_h, round(src_h * scale))
            resized_w = max(target_w, round(src_w * scale))
            if (src_h, src_w) != (resized_h, resized_w):
                f_arr = cv2.resize(f_arr, (resized_w, resized_h), interpolation=interp)
            top = (f_arr.shape[0] - target_h) // 2
            left = (f_arr.shape[1] - target_w) // 2
            f_arr = f_arr[top : top + target_h, left : left + target_w]

    if f_arr.ndim == 2:
        f_arr = f_arr[:, :, np.newaxis]

    if config.mean is not None and config.std is not None:
        mean_arr = np.asarray(config.mean, dtype=np.float32).reshape((1, 1, -1))
        std_arr = np.asarray(config.std, dtype=np.float32).reshape((1, 1, -1))
        f_arr = (f_arr - mean_arr) / std_arr

    if config.channel_order == "CHW":
        f_arr = np.transpose(f_arr, (2, 0, 1))

    return np.ascontiguousarray(f_arr, dtype=np.float32)


class LabeledSample(BaseModel):
    """Ground-truth labeled image sample."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image_id: str
    path: Path
    class_label: str
    label_index: int = Field(ge=0)


class LabeledImageDataset:
    """Indexed classification evaluation dataset preserving stable ``image_id`` and labels.

    Expects standard class-subdirectory layout::

        dataset_dir/
            class_a/
                img1.png
            class_b/
                nested/img2.jpg
    """

    def __init__(
        self,
        root_dir: str | Path,
        *,
        class_names: Sequence[str] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        if not self.root_dir.exists() or not self.root_dir.is_dir():
            raise EvaluationError(f"Evaluation dataset directory not found: {self.root_dir}")

        supported_files, _ = discover_dataset_files(self.root_dir)
        if not supported_files:
            raise EvaluationError(
                f"Evaluation dataset '{self.root_dir}' contains no supported images."
            )

        raw_pairs: list[tuple[str, Path, str]] = []
        discovered_labels: set[str] = set()
        for file_path in supported_files:
            rel_path = file_path.relative_to(self.root_dir)
            if len(rel_path.parts) < 2:
                raise EvaluationError(
                    f"Image '{rel_path.as_posix()}' is not inside a class subdirectory. "
                    "Classification evaluation expects '<dataset>/<class_label>/<image>'."
                )
            label = rel_path.parts[0]
            discovered_labels.add(label)
            raw_pairs.append((rel_path.as_posix(), file_path, label))

        if class_names is not None:
            ordered_classes = list(class_names)
            if len(ordered_classes) != len(set(ordered_classes)):
                raise EvaluationError("class_names must not contain duplicate class names.")
            if not ordered_classes:
                raise EvaluationError("class_names must not be empty.")
            unknown = discovered_labels - set(ordered_classes)
            if unknown:
                raise EvaluationError(
                    f"Dataset contains class labels not in class_names: {sorted(unknown)}."
                )
        else:
            ordered_classes = sorted(discovered_labels)

        self.class_names: list[str] = ordered_classes
        self.class_to_idx: dict[str, int] = {
            name: idx for idx, name in enumerate(self.class_names)
        }
        self.samples: list[LabeledSample] = [
            LabeledSample(
                image_id=image_id,
                path=path,
                class_label=label,
                label_index=self.class_to_idx[label],
            )
            for image_id, path, label in raw_pairs
        ]

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def __len__(self) -> int:
        return len(self.samples)

    def load_sample_image(self, sample: LabeledSample) -> np.ndarray:
        """Load the image array for ``sample``."""
        return load_image(sample.path, mode="preserve")

    def align_pre_degraded_directory(self, degraded_dir: str | Path) -> list[LabeledSample]:
        """Match a pre-degraded dataset directory 1-to-1 against clean samples by ``image_id``.

        Raises:
            EvaluationError: If any clean ``image_id`` is missing in ``degraded_dir`` or
                if class labels diverge.
        """
        deg_root = Path(degraded_dir)
        if not deg_root.exists() or not deg_root.is_dir():
            raise EvaluationError(f"Pre-degraded dataset directory not found: {deg_root}")

        deg_files, _ = discover_dataset_files(deg_root)
        by_rel: dict[str, Path] = {}
        by_stem_rel: dict[str, list[Path]] = {}
        for p in deg_files:
            rel = p.relative_to(deg_root)
            rel_posix = rel.as_posix()
            by_rel[rel_posix] = p
            stem_key = rel.with_suffix("").as_posix()
            by_stem_rel.setdefault(stem_key, []).append(p)

        aligned: list[LabeledSample] = []
        missing: list[str] = []
        for clean_sample in self.samples:
            matched_path = by_rel.get(clean_sample.image_id)
            if matched_path is None:
                stem_key = Path(clean_sample.image_id).with_suffix("").as_posix()
                candidates = by_stem_rel.get(stem_key, [])
                if len(candidates) == 1:
                    matched_path = candidates[0]
                elif len(candidates) > 1:
                    raise EvaluationError(
                        f"Ambiguous pre-degraded matches for '{clean_sample.image_id}' "
                        f"in '{deg_root}': {[str(c) for c in candidates]}."
                    )
            if matched_path is None:
                missing.append(clean_sample.image_id)
                continue

            deg_label = matched_path.relative_to(deg_root).parts[0]
            if deg_label != clean_sample.class_label:
                raise EvaluationError(
                    f"Label mismatch for '{clean_sample.image_id}': "
                    f"clean='{clean_sample.class_label}' vs degraded='{deg_label}'."
                )
            aligned.append(
                LabeledSample(
                    image_id=clean_sample.image_id,
                    path=matched_path,
                    class_label=clean_sample.class_label,
                    label_index=clean_sample.label_index,
                )
            )

        if missing:
            preview = ", ".join(missing[:5])
            raise EvaluationError(
                f"Pre-degraded directory '{deg_root}' is missing {len(missing)} image(s) "
                f"present in clean dataset (e.g. {preview})."
            )
        return aligned


class BaseModelAdapter(ABC):
    """Task-agnostic model inference adapter interface."""

    task_type: TaskType

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable identifier for the evaluated model."""


class BaseEvaluator(ABC):
    """Task-agnostic evaluator interface extensible to detection and segmentation."""

    task_type: TaskType

    @abstractmethod
    def evaluate(
        self,
        samples: Sequence[LabeledSample],
        model: BaseModelAdapter,
        *,
        class_names: Sequence[str],
        transform_fn: Any | None = None,
    ) -> Any:
        """Run evaluation over ``samples`` and return task-specific evaluation output."""
