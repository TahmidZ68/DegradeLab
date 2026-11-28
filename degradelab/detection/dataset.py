"""Modular COCO-format dataset loader and deterministic synthetic fixture generator."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from degradelab.core.base import EvaluationError, OptionalDependencyError
from degradelab.core.pipeline import DegradationPipeline
from degradelab.detection.transforms import (
    ComposeDetectionTransforms,
    PhotometricDegradationTransform,
    RandomHorizontalFlipDetection,
    ResizeDetection,
    ToTensorFloat32,
    validate_and_sanitize_boxes,
)
from degradelab.utils.io import load_image, save_image
from degradelab.utils.metadata import atomic_write_text


def _import_torch() -> Any:
    try:
        import torch as torch_mod
    except ImportError as exc:
        raise OptionalDependencyError(
            "PyTorch is not installed. Install detection dependencies with: "
            'pip install "degradelab[detection]"'
        ) from exc
    return torch_mod


@dataclass(frozen=True)
class CategoryMapping:
    """Bidirectional mapping between COCO ``category_id`` and contiguous ``1..K`` labels."""

    cat_id_to_label: dict[int, int]
    label_to_cat_id: dict[int, int]
    label_to_name: dict[int, str]
    coco_categories: list[dict[str, Any]]

    @property
    def num_classes(self) -> int:
        """Total model classes including background class ``0``."""
        return len(self.cat_id_to_label) + 1


class CocoDetectionDataset:
    """COCO-format object detection dataset returning ``(image_tensor, target_dict)``.

    Features:
        - Deterministic sorted discovery by COCO ``image_id``.
        - Contiguous ``1..K`` foreground class mapping (reserving ``0`` for background).
        - Converts COCO ``[x, y, w, h]`` annotations into clipped ``[x1, y1, x2, y2]`` boxes.
        - Supports optional coordinate-preserving DegradeLab photometric degradation
          and bounding-box-aware transforms.
    """

    def __init__(
        self,
        images_dir: str | Path,
        annotations_path: str | Path,
        *,
        transforms: Callable[[Any, dict[str, Any]], tuple[Any, dict[str, Any]]] | None = None,
        degradation_pipeline: DegradationPipeline | None = None,
        degradation_seed: int = 42,
        allow_geometric_degradations: bool = False,
        include_crowd: bool = False,
        min_box_area: float = 1.0,
        filter_empty_targets: bool = False,
        category_mapping: CategoryMapping | None = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.annotations_path = Path(annotations_path)
        if not self.images_dir.exists() or not self.images_dir.is_dir():
            raise EvaluationError(f"COCO images directory not found: {self.images_dir}")
        if not self.annotations_path.exists() or not self.annotations_path.is_file():
            raise EvaluationError(f"COCO annotations file not found: {self.annotations_path}")

        raw = json.loads(self.annotations_path.read_text(encoding="utf-8"))
        for required_key in ("images", "annotations", "categories"):
            if required_key not in raw:
                raise EvaluationError(
                    f"COCO annotation JSON '{self.annotations_path}' is missing '{required_key}'."
                )

        self.raw_coco: dict[str, Any] = raw
        self.include_crowd = include_crowd
        self.min_box_area = float(min_box_area)

        if category_mapping is not None:
            self.category_mapping = category_mapping
        else:
            sorted_cats = sorted(raw["categories"], key=lambda c: int(c["id"]))
            if not sorted_cats:
                raise EvaluationError("COCO categories list must not be empty.")
            cat_id_to_label: dict[int, int] = {}
            label_to_cat_id: dict[int, int] = {}
            label_to_name: dict[int, str] = {}
            for idx, cat in enumerate(sorted_cats, start=1):
                cid = int(cat["id"])
                cat_id_to_label[cid] = idx
                label_to_cat_id[idx] = cid
                label_to_name[idx] = str(cat["name"])
            self.category_mapping = CategoryMapping(
                cat_id_to_label=cat_id_to_label,
                label_to_cat_id=label_to_cat_id,
                label_to_name=label_to_name,
                coco_categories=list(sorted_cats),
            )

        anns_by_img: dict[int, list[dict[str, Any]]] = {}
        for ann in raw["annotations"]:
            if not include_crowd and int(ann.get("iscrowd", 0)) != 0:
                continue
            cat_id = int(ann["category_id"])
            if cat_id not in self.category_mapping.cat_id_to_label:
                continue
            img_id = int(ann["image_id"])
            anns_by_img.setdefault(img_id, []).append(ann)

        sorted_images = sorted(raw["images"], key=lambda im: int(im["id"]))
        self.samples: list[dict[str, Any]] = []
        for img_entry in sorted_images:
            img_id = int(img_entry["id"])
            img_anns = anns_by_img.get(img_id, [])
            if filter_empty_targets and not img_anns:
                continue
            self.samples.append(
                {
                    "image_id": img_id,
                    "file_name": str(img_entry["file_name"]),
                    "width": int(img_entry["width"]),
                    "height": int(img_entry["height"]),
                    "annotations": img_anns,
                }
            )

        if not self.samples:
            raise EvaluationError(
                f"No usable image samples found in COCO dataset '{self.annotations_path}'."
            )

        pipeline_steps: list[Callable[[Any, dict[str, Any]], tuple[Any, dict[str, Any]]]] = []
        if degradation_pipeline is not None:
            pipeline_steps.append(
                PhotometricDegradationTransform(
                    degradation_pipeline,
                    seed=degradation_seed,
                    allow_geometric=allow_geometric_degradations,
                )
            )
        if transforms is not None:
            pipeline_steps.append(transforms)
        else:
            pipeline_steps.append(ToTensorFloat32())
        self.transform_pipeline = ComposeDetectionTransforms(pipeline_steps)

    @property
    def num_classes(self) -> int:
        """Total number of classes including background class ``0``."""
        return self.category_mapping.num_classes

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Any, dict[str, Any]]:
        sample = self.samples[index]
        img_path = self.images_dir / sample["file_name"]
        image_np = load_image(img_path, mode="rgb")
        height, width = image_np.shape[:2]

        raw_boxes: list[list[float]] = []
        raw_labels: list[int] = []
        raw_areas: list[float] = []
        raw_crowds: list[int] = []

        for ann in sample["annotations"]:
            x, y, w, h = (float(v) for v in ann["bbox"])
            if w <= 0.0 or h <= 0.0:
                continue
            raw_boxes.append([x, y, x + w, y + h])
            raw_labels.append(self.category_mapping.cat_id_to_label[int(ann["category_id"])])
            raw_areas.append(float(ann.get("area", w * h)))
            raw_crowds.append(int(ann.get("iscrowd", 0)))

        boxes_np, labels_np, area_np, crowd_np = validate_and_sanitize_boxes(
            np.asarray(raw_boxes, dtype=np.float32) if raw_boxes else np.zeros((0, 4), np.float32),
            image_width=width,
            image_height=height,
            labels=(
                np.asarray(raw_labels, dtype=np.int64)
                if raw_labels
                else np.zeros((0,), np.int64)
            ),
            area=(
                np.asarray(raw_areas, dtype=np.float32)
                if raw_areas
                else np.zeros((0,), np.float32)
            ),
            iscrowd=(
                np.asarray(raw_crowds, dtype=np.int64)
                if raw_crowds
                else np.zeros((0,), np.int64)
            ),
            min_box_area=self.min_box_area,
        )

        target: dict[str, Any] = {
            "boxes": boxes_np,
            "labels": labels_np,
            "image_id": sample["image_id"],
            "file_name": sample["file_name"],
            "area": area_np,
            "iscrowd": crowd_np,
        }
        return self.transform_pipeline(image_np, target)


def build_default_transforms(
    *,
    train: bool,
    horizontal_flip_prob: float = 0.5,
    resize_to: tuple[int, int] | None = None,
) -> ComposeDetectionTransforms:
    """Construct standard bounding-box-safe transforms for training or validation."""
    steps: list[Callable[[Any, dict[str, Any]], tuple[Any, dict[str, Any]]]] = []
    if resize_to is not None:
        steps.append(ResizeDetection(resize_to))
    if train and horizontal_flip_prob > 0.0:
        steps.append(RandomHorizontalFlipDetection(prob=horizontal_flip_prob))
    steps.append(ToTensorFloat32())
    return ComposeDetectionTransforms(steps)


def detection_collate_fn(
    batch: list[tuple[Any, dict[str, Any]]],
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Collate variable-target object detection samples for Torchvision detectors."""
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def create_synthetic_coco_dataset(
    root_dir: str | Path,
    *,
    num_train_images: int = 8,
    num_val_images: int = 4,
    image_size: tuple[int, int] = (256, 256),
    seed: int = 42,
    overwrite: bool = True,
) -> dict[str, Path]:
    """Generate a deterministic synthetic COCO-format dataset fixture for CPU smoke tests.

    Draws crisp geometric objects (red squares, green circles) with exact COCO
    ``[x, y, w, h]`` bounding boxes so detectors and evaluators can be tested
    without downloading external datasets.
    """
    root = Path(root_dir)
    categories = [
        {"id": 1, "name": "square", "supercategory": "shape"},
        {"id": 2, "name": "circle", "supercategory": "shape"},
    ]
    height, width = image_size
    rng = np.random.Generator(np.random.PCG64(seed))

    def _build_split(split_name: str, count: int, start_img_id: int) -> tuple[Path, Path]:
        img_dir = root / split_name / "images"
        ann_path = root / split_name / "annotations.json"
        img_dir.mkdir(parents=True, exist_ok=True)

        images_meta: list[dict[str, Any]] = []
        annotations: list[dict[str, Any]] = []
        ann_id = 1

        for offset in range(count):
            img_id = start_img_id + offset
            file_name = f"{split_name}_{offset:04d}.png"

            # Mild structured background gradient
            yy, xx = np.meshgrid(
                np.linspace(25, 65, height, dtype=np.float32),
                np.linspace(25, 65, width, dtype=np.float32),
                indexing="ij",
            )
            bg = np.stack([yy, 0.5 * (xx + yy), xx], axis=2)
            noise = np.asarray(rng.normal(0.0, 2.5, size=bg.shape), dtype=np.float32)
            canvas = np.clip(bg + noise, 0.0, 255.0).astype(np.uint8)

            # Place 1 square and 1 circle in non-overlapping quadrants for clean ground truth
            sq_size = int(rng.integers(max(24, width // 6), max(32, width // 3)))
            sq_x = int(rng.integers(8, max(9, width // 2 - sq_size - 4)))
            sq_y = int(rng.integers(8, max(9, height - sq_size - 8)))
            cv2.rectangle(
                canvas,
                (sq_x, sq_y),
                (sq_x + sq_size, sq_y + sq_size),
                (230, 50, 50),
                thickness=-1,
            )

            rad = int(rng.integers(max(12, width // 12), max(16, width // 7)))
            cx = int(rng.integers(width // 2 + rad + 4, max(width // 2 + rad + 5, width - rad - 8)))
            cy = int(rng.integers(rad + 8, max(rad + 9, height - rad - 8)))
            cv2.circle(canvas, (cx, cy), rad, (50, 220, 90), thickness=-1)

            save_image(canvas, img_dir / file_name, overwrite=overwrite)
            images_meta.append(
                {
                    "id": img_id,
                    "file_name": file_name,
                    "width": width,
                    "height": height,
                }
            )

            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [float(sq_x), float(sq_y), float(sq_size), float(sq_size)],
                    "area": float(sq_size * sq_size),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

            c_x = float(cx - rad)
            c_y = float(cy - rad)
            c_wh = float(2 * rad)
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 2,
                    "bbox": [c_x, c_y, c_wh, c_wh],
                    "area": float(c_wh * c_wh),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        coco_payload = {
            "info": {"description": "DegradeLab synthetic COCO detection fixture"},
            "licenses": [],
            "images": images_meta,
            "annotations": annotations,
            "categories": categories,
        }
        atomic_write_text(
            ann_path,
            json.dumps(coco_payload, indent=2) + "\n",
            overwrite=overwrite,
        )
        return img_dir, ann_path

    train_images_dir, train_ann = _build_split("train", num_train_images, 1)
    val_images_dir, val_ann = _build_split("val", num_val_images, 1001)
    return {
        "root": root,
        "train_images_dir": train_images_dir,
        "train_annotations": train_ann,
        "val_images_dir": val_images_dir,
        "val_annotations": val_ann,
    }
