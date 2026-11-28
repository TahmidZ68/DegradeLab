"""ExDark PyTorch Dataset adapter and synthetic ExDark fixture generator."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from degradelab.core.base import EvaluationError
from degradelab.core.pipeline import DegradationPipeline
from degradelab.detection.dataset import CategoryMapping
from degradelab.detection.exdark.constants import (
    EXDARK_CLASSES,
    EXDARK_LIGHTING_CONDITIONS,
    EXDARK_TO_COCO_BY_EXDARK_ID,
)
from degradelab.detection.exdark.mapping import COCO_TOTAL_MODEL_CLASSES, LabelSpace
from degradelab.detection.exdark.parser import (
    ExDarkAnnotationIssue,
    ExDarkImageRecord,
    discover_exdark_dataset,
)
from degradelab.detection.exdark.splits import (
    ExDarkSplitSummary,
    SplitName,
    SplitStrategy,
    assign_exdark_splits,
    build_coco_dict_from_exdark_records,
)
from degradelab.detection.transforms import (
    ComposeDetectionTransforms,
    PhotometricDegradationTransform,
    ToTensorFloat32,
    validate_and_sanitize_boxes,
)
from degradelab.utils.io import load_image, save_image
from degradelab.utils.metadata import atomic_write_text


class ExDarkDetectionDataset:
    """PyTorch Dataset adapter for ExDark compatible with ``FasterRCNNDetector``.

    Supports both native ExDark contiguous labels (``label_space="exdark"``, 13 classes
    including background) and COCO-aligned sparse labels (``label_space="coco"``, 91 slots
    matching Torchvision's COCO-pretrained Faster R-CNN head).
    """

    def __init__(
        self,
        root_dir: str | Path,
        *,
        split: SplitName | None = None,
        split_strategy: SplitStrategy = "stratified",
        split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
        split_seed: int = 42,
        label_space: LabelSpace = "exdark",
        exclude_ambiguous: bool = False,
        include_ignore: bool = False,
        min_box_area: float = 1.0,
        filter_empty_targets: bool = False,
        transforms: Callable[[Any, dict[str, Any]], tuple[Any, dict[str, Any]]] | None = None,
        degradation_pipeline: DegradationPipeline | None = None,
        degradation_seed: int = 42,
        allow_geometric_degradations: bool = False,
        images_dir: str | Path | None = None,
        annotations_dir: str | Path | None = None,
        imageclasslist_path: str | Path | None = None,
    ) -> None:
        discovery = discover_exdark_dataset(
            root_dir,
            images_dir=images_dir,
            annotations_dir=annotations_dir,
            imageclasslist_path=imageclasslist_path,
        )
        self.root_dir = discovery.root_dir
        self.images_dir = discovery.images_dir
        self.annotations_dir = discovery.annotations_dir
        self.issues: list[ExDarkAnnotationIssue] = discovery.issues
        self.label_space: LabelSpace = label_space
        self.exclude_ambiguous = exclude_ambiguous
        self.include_ignore = include_ignore
        self.min_box_area = float(min_box_area)

        self.split_summary: ExDarkSplitSummary | None
        if split is not None:
            splits, split_summary = assign_exdark_splits(
                discovery.records,
                strategy=split_strategy,
                ratios=split_ratios,
                seed=split_seed,
            )
            selected = splits[split]
            self.split_summary = split_summary
        else:
            selected = list(discovery.records)
            self.split_summary = None

        coco_dict, category_mapping = build_coco_dict_from_exdark_records(
            selected,
            label_space=label_space,
            exclude_ambiguous=exclude_ambiguous,
            include_ignore=include_ignore,
            min_box_area=min_box_area,
        )
        self.category_mapping: CategoryMapping = category_mapping

        anns_by_img: dict[int, list[dict[str, Any]]] = {}
        for ann in coco_dict["annotations"]:
            anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

        filtered_records: list[ExDarkImageRecord] = []
        valid_img_ids: set[int] = set()
        for rec in selected:
            if filter_empty_targets and not anns_by_img.get(rec.image_id):
                continue
            filtered_records.append(rec)
            valid_img_ids.add(rec.image_id)

        if not filtered_records:
            raise EvaluationError(
                f"No usable ExDark samples found for split={split!r} under '{self.root_dir}'."
            )

        self.records: list[ExDarkImageRecord] = filtered_records
        self.raw_coco: dict[str, Any] = {
            **coco_dict,
            "images": [im for im in coco_dict["images"] if int(im["id"]) in valid_img_ids],
            "annotations": [
                ann for ann in coco_dict["annotations"] if int(ann["image_id"]) in valid_img_ids
            ],
        }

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
        """Total detector output classes (``91`` for COCO head, ``1+K`` for native ExDark)."""
        if self.label_space == "coco":
            return COCO_TOTAL_MODEL_CLASSES
        return self.category_mapping.num_classes

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Any, dict[str, Any]]:
        record = self.records[index]
        image_np = load_image(record.image_path, mode="rgb")
        height, width = image_np.shape[:2]

        raw_boxes: list[list[float]] = []
        raw_labels: list[int] = []
        raw_areas: list[float] = []
        raw_crowds: list[int] = []

        for box in record.boxes:
            if not self.include_ignore and box.ignore != 0:
                continue
            spec = EXDARK_TO_COCO_BY_EXDARK_ID[box.exdark_class_id]
            if self.exclude_ambiguous and spec.is_ambiguous:
                continue

            cat_key = spec.coco_id if self.label_space == "coco" else spec.exdark_id
            label_idx = self.category_mapping.cat_id_to_label[cat_key]
            raw_boxes.append([box.left, box.top, box.left + box.width, box.top + box.height])
            raw_labels.append(label_idx)
            raw_areas.append(box.width * box.height)
            raw_crowds.append(0)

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
            "image_id": record.image_id,
            "file_name": record.relative_path,
            "area": area_np,
            "iscrowd": crowd_np,
        }
        return self.transform_pipeline(image_np, target)


def filter_coco_predictions_to_mapped(
    predictions: Sequence[dict[str, Any]],
    category_mapping: CategoryMapping,
) -> list[dict[str, Any]]:
    """Filter 91-class COCO detector predictions to only mapped ExDark-equivalent IDs."""
    allowed_labels = set(category_mapping.label_to_cat_id.keys())
    filtered: list[dict[str, Any]] = []
    for pred in predictions:
        labels = pred["labels"]
        keep_mask = [int(lbl) in allowed_labels for lbl in labels.tolist()]
        if hasattr(labels, "new_tensor"):
            mask_tensor = labels.new_tensor(keep_mask, dtype=labels.dtype).bool()
            filtered.append(
                {
                    "image_id": pred["image_id"],
                    "boxes": pred["boxes"][mask_tensor],
                    "scores": pred["scores"][mask_tensor],
                    "labels": pred["labels"][mask_tensor],
                }
            )
        else:
            mask_arr = np.asarray(keep_mask, dtype=bool)
            filtered.append(
                {
                    "image_id": pred["image_id"],
                    "boxes": np.asarray(pred["boxes"])[mask_arr],
                    "scores": np.asarray(pred["scores"])[mask_arr],
                    "labels": np.asarray(pred["labels"])[mask_arr],
                }
            )
    return filtered


def create_synthetic_exdark_dataset(
    root_dir: str | Path,
    *,
    classes: Sequence[tuple[int, str]] | None = None,
    images_per_class: int = 3,
    image_size: tuple[int, int] = (160, 192),
    seed: int = 42,
    include_edge_cases: bool = False,
    overwrite: bool = True,
) -> Path:
    """Create a synthetic ExDark-format directory fixture for automated tests.

    Writes ``Images/<ClassName>/*.jpg``, ``Groundtruth/<ClassName>/*.jpg.txt`` using
    ``% bbGt version=3`` format, and ``Groundtruth/imageclasslist.txt``.
    """
    root = Path(root_dir)
    selected_classes = list(classes) if classes is not None else list(EXDARK_CLASSES[:4])
    height, width = image_size
    rng = np.random.Generator(np.random.PCG64(seed))

    list_lines = ["Name Class Light In/Out Train/Val/Test"]
    lighting_ids = sorted(EXDARK_LIGHTING_CONDITIONS.keys())
    img_counter = 1

    for cls_id, cls_name in selected_classes:
        for idx in range(images_per_class):
            filename = f"2015_{img_counter:05d}.jpg"
            img_counter += 1
            light_id = lighting_ids[(cls_id + idx) % len(lighting_ids)]
            env_id = 1 if (idx % 2 == 0) else 2
            split_id = (idx % 3) + 1

            # Dim synthetic background simulating low-light intensity distribution
            base_val = float(rng.uniform(12.0, 42.0))
            canvas = np.clip(
                rng.normal(base_val, 4.0, size=(height, width, 3)),
                0.0,
                255.0,
            ).astype(np.uint8)

            bx = int(rng.integers(12, max(13, width // 2 - 20)))
            by = int(rng.integers(12, max(13, height // 2 - 20)))
            bw = int(rng.integers(24, max(28, width // 3)))
            bh = int(rng.integers(24, max(28, height // 3)))
            color = (
                int(60 + (cls_id * 37) % 180),
                int(80 + (cls_id * 53) % 160),
                int(90 + (cls_id * 71) % 150),
            )
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), color, thickness=-1)

            img_path = root / "Images" / cls_name / filename
            save_image(canvas, img_path, overwrite=overwrite)

            bbgt_lines = [
                "% bbGt version=3",
                f"{cls_name} {bx} {by} {bw} {bh} 0 0 0 0 0 0 0",
            ]
            # Add secondary object in first sample of each class to test multi-box parsing
            if idx == 0 and len(selected_classes) > 1:
                other_name = selected_classes[-1][1]
                ox = min(width - 36, bx + bw + 8)
                oy = min(height - 36, by + 6)
                cv2.rectangle(canvas, (ox, oy), (ox + 28, oy + 28), (180, 190, 90), thickness=-1)
                save_image(canvas, img_path, overwrite=True)
                bbgt_lines.append(f"{other_name} {ox} {oy} 28 28 0 0 0 0 0 0 0")

            if include_edge_cases and cls_id == selected_classes[0][0] and idx == 1:
                # Out-of-bounds box (flagged for clipping) + degenerate zero-width box
                bbgt_lines.append(f"{cls_name} -5 10 40 30 0 0 0 0 0 0 0")
                bbgt_lines.append(f"{cls_name} 10 10 0 20 0 0 0 0 0 0 0")

            ann_path = root / "Groundtruth" / cls_name / f"{filename}.txt"
            atomic_write_text(ann_path, "\n".join(bbgt_lines) + "\n", overwrite=overwrite)
            list_lines.append(f"{filename} {cls_id} {light_id} {env_id} {split_id}")

    atomic_write_text(
        root / "Groundtruth" / "imageclasslist.txt",
        "\n".join(list_lines) + "\n",
        overwrite=overwrite,
    )
    return root
