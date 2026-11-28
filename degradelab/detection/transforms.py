"""Bounding-box-aware transforms and photometric DegradeLab integration for detection."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import cv2
import numpy as np

from degradelab.core.base import InvalidImageError, InvalidParameterError, OptionalDependencyError
from degradelab.core.pipeline import DegradationPipeline
from degradelab.core.registry import CorruptionRegistry
from degradelab.core.registry import registry as default_registry


def _import_torch() -> Any:
    try:
        import torch as torch_mod
    except ImportError as exc:
        raise OptionalDependencyError(
            "PyTorch is not installed. Install detection dependencies with: "
            'pip install "degradelab[detection]"'
        ) from exc
    return torch_mod


def validate_and_sanitize_boxes(
    boxes: np.ndarray,
    *,
    image_width: int,
    image_height: int,
    labels: np.ndarray | None = None,
    area: np.ndarray | None = None,
    iscrowd: np.ndarray | None = None,
    min_box_area: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Validate, clip to image bounds, and filter degenerate ``[x1, y1, x2, y2]`` boxes."""
    if image_width < 1 or image_height < 1:
        raise InvalidImageError(
            f"Image dimensions must be >= 1x1, got {image_width}x{image_height}."
        )

    arr = np.asarray(boxes, dtype=np.float32)
    if arr.size == 0:
        empty_boxes = np.zeros((0, 4), dtype=np.float32)
        empty_labels = np.zeros((0,), dtype=np.int64) if labels is not None else None
        empty_area = np.zeros((0,), dtype=np.float32) if area is not None else None
        empty_crowd = np.zeros((0,), dtype=np.int64) if iscrowd is not None else None
        return empty_boxes, empty_labels, empty_area, empty_crowd

    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Expected boxes of shape (N, 4), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Bounding boxes contain NaN or Inf coordinates.")

    n_boxes = arr.shape[0]
    if labels is not None and len(labels) != n_boxes:
        raise ValueError(f"labels length ({len(labels)}) must match boxes ({n_boxes}).")
    if area is not None and len(area) != n_boxes:
        raise ValueError(f"area length ({len(area)}) must match boxes ({n_boxes}).")
    if iscrowd is not None and len(iscrowd) != n_boxes:
        raise ValueError(f"iscrowd length ({len(iscrowd)}) must match boxes ({n_boxes}).")

    clipped = arr.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0.0, float(image_width))
    clipped[:, 2] = np.clip(clipped[:, 2], 0.0, float(image_width))
    clipped[:, 1] = np.clip(clipped[:, 1], 0.0, float(image_height))
    clipped[:, 3] = np.clip(clipped[:, 3], 0.0, float(image_height))

    widths = clipped[:, 2] - clipped[:, 0]
    heights = clipped[:, 3] - clipped[:, 1]
    computed_area = widths * heights
    keep = (widths > 0.0) & (heights > 0.0) & (computed_area >= float(min_box_area))

    filtered_boxes = np.ascontiguousarray(clipped[keep], dtype=np.float32)
    filtered_labels = (
        np.ascontiguousarray(np.asarray(labels, dtype=np.int64)[keep])
        if labels is not None
        else None
    )
    filtered_area = (
        np.ascontiguousarray(computed_area[keep], dtype=np.float32)
        if area is not None
        else None
    )
    filtered_crowd = (
        np.ascontiguousarray(np.asarray(iscrowd, dtype=np.int64)[keep])
        if iscrowd is not None
        else None
    )
    return filtered_boxes, filtered_labels, filtered_area, filtered_crowd


def assert_valid_boxes(
    boxes: Any,
    *,
    image_width: int,
    image_height: int,
) -> None:
    """Assert strict ``[x1, y1, x2, y2]`` geometric validity within ``[0, W] x [0, H]``."""
    arr = np.asarray(boxes.detach().cpu().numpy() if hasattr(boxes, "detach") else boxes)
    if arr.size == 0:
        return
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Invalid boxes shape {arr.shape}; expected (N, 4).")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Boxes contain non-finite coordinates.")
    if np.any(arr[:, 0] < -1e-5) or np.any(arr[:, 1] < -1e-5):
        raise ValueError("Boxes contain negative coordinates.")
    if np.any(arr[:, 2] > image_width + 1e-5) or np.any(arr[:, 3] > image_height + 1e-5):
        raise ValueError(
            f"Boxes exceed image dimensions {image_width}x{image_height}."
        )
    if np.any(arr[:, 2] <= arr[:, 0]) or np.any(arr[:, 3] <= arr[:, 1]):
        raise ValueError("Boxes contain zero or negative width/height (x2 <= x1 or y2 <= y1).")


def validate_photometric_pipeline(
    pipeline: DegradationPipeline,
    *,
    registry: CorruptionRegistry = default_registry,
    allow_geometric: bool = False,
) -> None:
    """Ensure ``pipeline`` contains only coordinate-preserving photometric degradations.

    Geometric/spatial warps (``affine_transform``, ``perspective_transform``,
    ``elastic_transform``, ``random_occlusion``), ``zoom_blur``, and
    dimension-changing ``resolution_downscale(preserve_dimensions=False)`` are
    blocked unless ``allow_geometric=True`` once box warping is explicitly validated.
    """
    if allow_geometric:
        return

    for step in pipeline.steps:
        if not step.enabled:
            continue
        corr = registry.get(step.corruption)
        if corr.category == "spatial" or corr.transforms_alpha:
            raise InvalidParameterError(
                f"Geometric/spatial corruption '{step.corruption}' is disallowed for "
                "object detection until bounding-box warping is explicitly validated."
            )
        if step.corruption == "zoom_blur":
            raise InvalidParameterError(
                "Corruption 'zoom_blur' introduces radial spatial displacement and is "
                "disallowed when allow_geometric=False."
            )
        if step.corruption == "resolution_downscale":
            preserve = step.params.get("preserve_dimensions", True)
            if preserve is False:
                raise InvalidParameterError(
                    "Corruption 'resolution_downscale' with preserve_dimensions=False "
                    "alters image dimensions without transforming bounding boxes."
                )


class ComposeDetectionTransforms:
    """Apply a sequence of ``(image, target) -> (image, target)`` transforms."""

    def __init__(
        self,
        transforms: Sequence[Callable[[Any, dict[str, Any]], tuple[Any, dict[str, Any]]]],
    ) -> None:
        self.transforms = list(transforms)

    def __call__(self, image: Any, target: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        current_img = image
        current_target = target
        for transform in self.transforms:
            current_img, current_target = transform(current_img, current_target)
        return current_img, current_target


class PhotometricDegradationTransform:
    """Apply a coordinate-preserving DegradeLab ``DegradationPipeline`` to detection images."""

    def __init__(
        self,
        pipeline: DegradationPipeline,
        *,
        seed: int | None = None,
        allow_geometric: bool = False,
    ) -> None:
        validate_photometric_pipeline(pipeline, allow_geometric=allow_geometric)
        self.pipeline = pipeline
        self.seed = seed

    def __call__(
        self,
        image: np.ndarray,
        target: dict[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise InvalidImageError(
                f"PhotometricDegradationTransform expects RGB (H, W, 3) array, got {arr.shape}."
            )
        raw_id = target.get("file_name") or target.get("image_id", "default")
        if hasattr(raw_id, "item"):
            raw_id = raw_id.item()
        degraded = self.pipeline.apply(arr, seed=self.seed, image_id=str(raw_id))
        if degraded.shape[:2] != arr.shape[:2]:
            raise InvalidImageError(
                f"Degradation pipeline changed image dimensions from {arr.shape[:2]} "
                f"to {degraded.shape[:2]}, invalidating bounding boxes."
            )
        return degraded, target


class RandomHorizontalFlipDetection:
    """Horizontally flip RGB image and ``[x1, y1, x2, y2]`` bounding boxes."""

    def __init__(self, prob: float = 0.5, *, seed: int | None = None) -> None:
        if prob < 0.0 or prob > 1.0:
            raise ValueError(f"Horizontal flip probability must be in [0, 1], got {prob}.")
        self.prob = float(prob)
        self._rng = np.random.Generator(np.random.PCG64(seed)) if seed is not None else None

    def _should_flip(self) -> bool:
        if self.prob <= 0.0:
            return False
        if self.prob >= 1.0:
            return True
        if self._rng is not None:
            return bool(self._rng.random() < self.prob)
        torch_mod = _import_torch()
        return bool(float(torch_mod.rand(1).item()) < self.prob)

    def __call__(
        self,
        image: np.ndarray,
        target: dict[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if not self._should_flip():
            return image, target

        arr = np.asarray(image)
        height, width = arr.shape[:2]
        flipped = np.ascontiguousarray(arr[:, ::-1, :])

        new_target = dict(target)
        boxes = np.asarray(target["boxes"], dtype=np.float32)
        if boxes.size > 0:
            flipped_boxes = boxes.copy()
            flipped_boxes[:, 0] = float(width) - boxes[:, 2]
            flipped_boxes[:, 2] = float(width) - boxes[:, 0]
            clean_boxes, clean_labels, clean_area, clean_crowd = validate_and_sanitize_boxes(
                flipped_boxes,
                image_width=width,
                image_height=height,
                labels=target.get("labels"),
                area=target.get("area"),
                iscrowd=target.get("iscrowd"),
            )
            new_target["boxes"] = clean_boxes
            if clean_labels is not None:
                new_target["labels"] = clean_labels
            if clean_area is not None:
                new_target["area"] = clean_area
            if clean_crowd is not None:
                new_target["iscrowd"] = clean_crowd

        return flipped, new_target


class ResizeDetection:
    """Deterministically resize RGB image and scale ``[x1, y1, x2, y2]`` boxes."""

    def __init__(self, target_size: tuple[int, int]) -> None:
        target_h, target_w = target_size
        if target_h < 1 or target_w < 1:
            raise ValueError(f"target_size dimensions must be >= 1, got {target_size}.")
        self.target_h = int(target_h)
        self.target_w = int(target_w)

    def __call__(
        self,
        image: np.ndarray,
        target: dict[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        arr = np.asarray(image)
        src_h, src_w = arr.shape[:2]
        if (src_h, src_w) == (self.target_h, self.target_w):
            return arr, target

        resized = cv2.resize(
            arr,
            (self.target_w, self.target_h),
            interpolation=cv2.INTER_LINEAR,
        )
        scale_x = float(self.target_w) / float(src_w)
        scale_y = float(self.target_h) / float(src_h)

        new_target = dict(target)
        boxes = np.asarray(target["boxes"], dtype=np.float32)
        if boxes.size > 0:
            scaled = boxes.copy()
            scaled[:, [0, 2]] *= scale_x
            scaled[:, [1, 3]] *= scale_y
            clean_boxes, clean_labels, clean_area, clean_crowd = validate_and_sanitize_boxes(
                scaled,
                image_width=self.target_w,
                image_height=self.target_h,
                labels=target.get("labels"),
                area=target.get("area"),
                iscrowd=target.get("iscrowd"),
            )
            new_target["boxes"] = clean_boxes
            if clean_labels is not None:
                new_target["labels"] = clean_labels
            if clean_area is not None:
                new_target["area"] = clean_area
            if clean_crowd is not None:
                new_target["iscrowd"] = clean_crowd

        return np.ascontiguousarray(resized), new_target


class ToTensorFloat32:
    """Convert NumPy RGB image and box targets into Torchvision Faster R-CNN tensors."""

    def __call__(
        self,
        image: np.ndarray,
        target: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        torch_mod = _import_torch()
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, np.newaxis], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise InvalidImageError(f"Expected (H, W, 3) RGB image, got shape {arr.shape}.")

        if np.issubdtype(arr.dtype, np.floating):
            f_arr = np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)
        elif arr.dtype == np.uint8:
            f_arr = arr.astype(np.float32) / 255.0
        else:
            raise InvalidImageError(f"Unsupported image dtype '{arr.dtype}' for detection tensor.")

        chw = np.ascontiguousarray(np.transpose(f_arr, (2, 0, 1)), dtype=np.float32)
        image_tensor = torch_mod.from_numpy(chw)

        height, width = arr.shape[:2]
        boxes_np = np.asarray(target["boxes"], dtype=np.float32).reshape((-1, 4))
        assert_valid_boxes(boxes_np, image_width=width, image_height=height)

        labels_np = np.asarray(target["labels"], dtype=np.int64).reshape((-1,))
        area_np = np.asarray(
            target.get(
                "area",
                (boxes_np[:, 2] - boxes_np[:, 0]) * (boxes_np[:, 3] - boxes_np[:, 1]),
            ),
            dtype=np.float32,
        ).reshape((-1,))
        iscrowd_np = np.asarray(
            target.get("iscrowd", np.zeros((len(boxes_np),), dtype=np.int64)),
            dtype=np.int64,
        ).reshape((-1,))

        image_id_val = int(target["image_id"])
        tensor_target: dict[str, Any] = {
            "boxes": torch_mod.from_numpy(np.ascontiguousarray(boxes_np)),
            "labels": torch_mod.from_numpy(np.ascontiguousarray(labels_np)),
            "image_id": torch_mod.tensor(image_id_val, dtype=torch_mod.int64),
            "area": torch_mod.from_numpy(np.ascontiguousarray(area_np)),
            "iscrowd": torch_mod.from_numpy(np.ascontiguousarray(iscrowd_np)),
        }
        return image_tensor, tensor_target
