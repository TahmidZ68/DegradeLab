"""Official COCO object detection evaluation metrics (AP, AP50, AP75)."""

from __future__ import annotations

import contextlib
import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from degradelab.core.base import EvaluationError, OptionalDependencyError
from degradelab.detection.dataset import CategoryMapping


def _import_pycocotools() -> tuple[Any, Any]:
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise OptionalDependencyError(
            "pycocotools is not installed. Install detection dependencies with: "
            'pip install "degradelab[detection]"'
        ) from exc
    return COCO, COCOeval


class CocoDetectionMetrics(BaseModel):
    """Standard COCO bounding-box evaluation metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ap: float = Field(ge=0.0, le=1.0)
    ap50: float = Field(ge=0.0, le=1.0)
    ap75: float = Field(ge=0.0, le=1.0)
    ap_small: float | None = None
    ap_medium: float | None = None
    ap_large: float | None = None
    ar_1: float = Field(ge=0.0, le=1.0)
    ar_10: float = Field(ge=0.0, le=1.0)
    ar_100: float = Field(ge=0.0, le=1.0)
    per_class_ap: dict[str, float] = Field(default_factory=dict)
    num_images: int = Field(ge=0)
    num_ground_truth: int = Field(ge=0)
    num_predictions: int = Field(ge=0)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return np.asarray(value.detach().cpu().numpy())
    return np.asarray(value)


def predictions_to_coco_results(
    predictions: Sequence[dict[str, Any]],
    *,
    category_mapping: CategoryMapping | None = None,
) -> list[dict[str, Any]]:
    """Convert Faster R-CNN prediction dicts into COCO ``[x, y, w, h]`` result records."""
    coco_results: list[dict[str, Any]] = []
    for pred in predictions:
        raw_img_id = pred["image_id"]
        img_id = int(raw_img_id.item()) if hasattr(raw_img_id, "item") else int(raw_img_id)

        boxes = _to_numpy(pred["boxes"]).reshape((-1, 4))
        scores = _to_numpy(pred["scores"]).reshape((-1,))
        labels = _to_numpy(pred["labels"]).reshape((-1,))

        if not (len(boxes) == len(scores) == len(labels)):
            raise EvaluationError(
                f"Mismatched prediction tensor lengths for image_id={img_id}: "
                f"boxes={len(boxes)}, scores={len(scores)}, labels={len(labels)}."
            )

        for box, score, label in zip(boxes, scores, labels, strict=True):
            x1, y1, x2, y2 = (float(c) for c in box)
            w = x2 - x1
            h = y2 - y1
            if w <= 0.0 or h <= 0.0:
                continue
            label_int = int(label)
            if category_mapping is not None:
                if label_int not in category_mapping.label_to_cat_id:
                    continue
                cat_id = category_mapping.label_to_cat_id[label_int]
            else:
                cat_id = label_int

            coco_results.append(
                {
                    "image_id": img_id,
                    "category_id": cat_id,
                    "bbox": [x1, y1, w, h],
                    "score": float(score),
                }
            )
    return coco_results


def _sanitize_coco_stat(val: float) -> float | None:
    if val < 0.0:
        return None
    return float(np.clip(val, 0.0, 1.0))


def evaluate_coco_detections(
    ground_truth: str | Path | dict[str, Any],
    predictions: Sequence[dict[str, Any]],
    *,
    category_mapping: CategoryMapping | None = None,
    image_ids: Sequence[int] | None = None,
) -> CocoDetectionMetrics:
    """Run official ``pycocotools`` bbox evaluation and return ``AP``, ``AP50``, ``AP75``."""
    coco_cls, coco_eval_cls = _import_pycocotools()

    if isinstance(ground_truth, (str, Path)):
        gt_path = Path(ground_truth)
        if not gt_path.exists():
            raise EvaluationError(f"Ground-truth COCO JSON not found: {gt_path}")
        gt_dict = json.loads(gt_path.read_text(encoding="utf-8"))
    else:
        gt_dict = dict(ground_truth)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = coco_cls()
        coco_gt.dataset = gt_dict
        coco_gt.createIndex()

    eval_image_ids = (
        [int(i) for i in image_ids]
        if image_ids is not None
        else [int(im["id"]) for im in gt_dict.get("images", [])]
    )
    num_gt = len(gt_dict.get("annotations", []))
    coco_results = predictions_to_coco_results(predictions, category_mapping=category_mapping)

    if not coco_results or num_gt == 0 or not eval_image_ids:
        return CocoDetectionMetrics(
            ap=0.0,
            ap50=0.0,
            ap75=0.0,
            ap_small=None,
            ap_medium=None,
            ap_large=None,
            ar_1=0.0,
            ar_10=0.0,
            ar_100=0.0,
            per_class_ap={},
            num_images=len(eval_image_ids),
            num_ground_truth=num_gt,
            num_predictions=len(coco_results),
        )

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(coco_results)
        coco_eval = coco_eval_cls(coco_gt, coco_dt, "bbox")
        coco_eval.params.imgIds = eval_image_ids
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    stats = coco_eval.stats
    ap = float(max(0.0, stats[0]))
    ap50 = float(max(0.0, stats[1]))
    ap75 = float(max(0.0, stats[2]))

    per_class_ap: dict[str, float] = {}
    precision = coco_eval.eval.get("precision")
    if precision is not None and precision.ndim == 5:
        cat_ids = list(coco_eval.params.catIds)
        cats_meta = coco_gt.cats
        for k_idx, cat_id in enumerate(cat_ids):
            # areaRng=0 (all), maxDet=2 (100)
            p_slice = precision[:, :, k_idx, 0, 2]
            valid = p_slice[p_slice > -1]
            cat_name = str(cats_meta[cat_id]["name"]) if cat_id in cats_meta else str(cat_id)
            per_class_ap[cat_name] = float(np.mean(valid)) if valid.size > 0 else 0.0

    return CocoDetectionMetrics(
        ap=float(np.clip(ap, 0.0, 1.0)),
        ap50=float(np.clip(ap50, 0.0, 1.0)),
        ap75=float(np.clip(ap75, 0.0, 1.0)),
        ap_small=_sanitize_coco_stat(float(stats[3])),
        ap_medium=_sanitize_coco_stat(float(stats[4])),
        ap_large=_sanitize_coco_stat(float(stats[5])),
        ar_1=float(np.clip(max(0.0, float(stats[6])), 0.0, 1.0)),
        ar_10=float(np.clip(max(0.0, float(stats[7])), 0.0, 1.0)),
        ar_100=float(np.clip(max(0.0, float(stats[8])), 0.0, 1.0)),
        per_class_ap=per_class_ap,
        num_images=len(eval_image_ids),
        num_ground_truth=num_gt,
        num_predictions=len(coco_results),
    )
