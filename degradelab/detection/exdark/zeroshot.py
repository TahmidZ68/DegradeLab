"""Zero-shot COCO-pretrained Faster R-CNN evaluation for ExDark (Track 2A)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from degradelab.core.base import EvaluationError
from degradelab.core.random import derive_seed
from degradelab.detection.config import ModelConfig
from degradelab.detection.dataset import (
    CategoryMapping,
    CocoDetectionDataset,
    build_default_transforms,
    detection_collate_fn,
)
from degradelab.detection.exdark.constants import EXDARK_TO_COCO_BY_NAME
from degradelab.detection.exdark.dataset import filter_coco_predictions_to_mapped
from degradelab.detection.exdark.mapping import (
    COCO_TOTAL_MODEL_CLASSES,
    build_exdark_category_mapping,
)
from degradelab.detection.exdark.parser import ExDarkImageRecord, discover_exdark_dataset
from degradelab.detection.metrics import CocoDetectionMetrics, evaluate_coco_detections
from degradelab.detection.models import (
    BaseDetectorAdapter,
    FasterRCNNDetector,
    build_faster_rcnn_detector,
)
from degradelab.detection.seed import seed_worker, set_global_seed
from degradelab.utils.metadata import atomic_write_text, utc_timestamp_iso

EvaluationScope = Literal["smoke_subset", "full_split"]
SplitSource = Literal["official", "duplicate_aware", "custom"]
ClassScopeMode = Literal["all_12", "strict_10"]
ClassScopeRun = Literal["all_12", "strict_10", "both"]
AnnotationGeometryMode = Literal["clipped", "raw"]
AnnotationGeometryRun = Literal["clipped", "raw", "both"]

_COCO_NAME_TO_EXDARK_NAME: dict[str, str] = {
    **{spec.exdark_name.lower(): spec.exdark_name for spec in EXDARK_TO_COCO_BY_NAME.values()},
    **{spec.coco_name.lower(): spec.exdark_name for spec in EXDARK_TO_COCO_BY_NAME.values()},
}


class ExDarkZeroShotEvalConfig(BaseModel):
    """Configuration for reproducible Track 2A COCO zero-shot evaluation on ExDark."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str = "phase2a_zeroshot_coco_exdark"
    split_source: SplitSource = "official"
    split_name: Literal["train", "val", "test"] = "test"
    images_dir: Path = Path("data/ExDark/ExDark")
    annotations_json: Path = Path("experiments/runs/exdark_audit/coco_splits/test.json")
    exdark_root: Path | None = Path("data/ExDark")
    benchmark_freeze_manifest: Path | None = Path(
        "experiments/runs/exdark_audit/benchmark_freeze_manifest.json"
    )
    output_dir: Path = Path("experiments/runs/phase2a_zeroshot")
    class_scope: ClassScopeRun = "both"
    annotation_geometry: AnnotationGeometryRun = "both"
    model: ModelConfig = Field(
        default_factory=lambda: ModelConfig(
            architecture="fasterrcnn_resnet50_fpn_v2",
            pretrained=True,
            pretrained_backbone=True,
            num_classes=COCO_TOTAL_MODEL_CLASSES,
            preserve_coco_head_if_compatible=True,
        )
    )
    batch_size: int = Field(default=4, ge=1)
    num_workers: int = Field(default=0, ge=0)
    device: str = "auto"
    seed: int = Field(default=42, ge=0)
    max_images: int | None = Field(default=None, ge=1)
    subset_seed: int = Field(default=42, ge=0)
    save_predictions: bool = True
    overwrite: bool = True

    @model_validator(mode="after")
    def _validate_coco_head_and_raw_root(self) -> ExDarkZeroShotEvalConfig:
        if self.model.num_classes is None:
            self.model = self.model.model_copy(
                update={
                    "num_classes": COCO_TOTAL_MODEL_CLASSES,
                    "preserve_coco_head_if_compatible": True,
                }
            )
        elif self.model.num_classes != COCO_TOTAL_MODEL_CLASSES:
            raise ValueError(
                "Zero-shot COCO evaluation must preserve the 91-slot COCO classification head "
                f"(expected num_classes={COCO_TOTAL_MODEL_CLASSES}, got {self.model.num_classes})."
            )
        if self.model.pretrained and not self.model.preserve_coco_head_if_compatible:
            raise ValueError(
                "Zero-shot COCO evaluation requires preserve_coco_head_if_compatible=True so the "
                "pretrained 91-slot head is never replaced."
            )
        if self.annotation_geometry in ("raw", "both") and self.exdark_root is None:
            raise ValueError(
                "exdark_root must be provided when annotation_geometry is 'raw' or 'both'."
            )
        return self


def load_zeroshot_config(path: str | Path) -> ExDarkZeroShotEvalConfig:
    """Load and validate ``ExDarkZeroShotEvalConfig`` from YAML or JSON."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Zero-shot config file not found: {in_path}")
    text = in_path.read_text(encoding="utf-8")
    raw = (
        yaml.safe_load(text)
        if in_path.suffix.lower() in (".yaml", ".yml")
        else json.loads(text)
    )
    return ExDarkZeroShotEvalConfig.model_validate(raw)


def save_zeroshot_config(
    config: ExDarkZeroShotEvalConfig,
    path: str | Path,
    *,
    overwrite: bool = True,
) -> Path:
    """Serialize ``ExDarkZeroShotEvalConfig`` atomically to YAML or JSON."""
    out_path = Path(path)
    payload = config.model_dump(mode="json")
    content = (
        yaml.safe_dump(payload, sort_keys=False)
        if out_path.suffix.lower() in (".yaml", ".yml")
        else json.dumps(payload, indent=2) + "\n"
    )
    return atomic_write_text(out_path, content, overwrite=overwrite)


class ModelProvenance(BaseModel):
    """Exact weight, head-preservation, and threshold metadata for zero-shot evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    architecture: str
    pretrained: bool
    weights_name: str
    num_classes: int = Field(ge=2)
    coco_head_preserved: bool
    classifier_out_features: int = Field(ge=2)
    head_replaced: bool
    box_score_thresh: float
    box_nms_thresh: float
    box_detections_per_img: int


class CategoryMappingAudit(BaseModel):
    """Verification that GT and filtered predictions share the exact same COCO category IDs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    class_scope: ClassScopeMode
    exclude_ambiguous: bool
    excluded_ambiguous_classes: list[str]
    active_coco_category_ids: list[int]
    active_coco_category_names: list[str]
    gt_category_ids_verified: list[int]
    prediction_allowed_ids_verified: list[int]
    gt_and_prediction_ids_match: bool
    excluded_gt_annotation_count: int = Field(ge=0)


class ClassEvalSummary(BaseModel):
    """Per-category AP alongside GT/prediction counts and presence indicator."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    coco_id: int
    coco_name: str
    exdark_name: str
    gt_count: int = Field(ge=0)
    pred_count: int = Field(ge=0)
    gt_present: bool
    ap: float | None = None


class ConditionSliceMetrics(BaseModel):
    """COCO evaluation metrics plus GT/prediction/edge-case counts for a dataset slice."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    slice_name: str
    num_images: int = Field(ge=0)
    num_ground_truth: int = Field(ge=0)
    num_predictions: int = Field(ge=0)
    images_with_zero_gt: int = Field(ge=0)
    images_with_zero_predictions: int = Field(ge=0)
    present_categories: list[str]
    absent_categories: list[str]
    defined_ap: float | None = None
    defined_ap50: float | None = None
    defined_ap75: float | None = None
    defined_ar_100: float | None = None
    per_class_ap_defined: dict[str, float | None] = Field(default_factory=dict)
    undefined_ap_policy: str = (
        "Categories or slices with 0 ground-truth boxes report AP=None ('n/a (0 GT)') "
        "rather than 0.0; macro AP averages only categories with >= 1 GT instance."
    )
    metrics: CocoDetectionMetrics


class ExDarkZeroShotRunResult(BaseModel):
    """Complete evaluation breakdown for one (class_scope, annotation_geometry) protocol."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol_id: str
    class_scope: ClassScopeMode
    annotation_geometry: AnnotationGeometryMode
    raw_out_of_bounds_boxes_in_gt: int = Field(ge=0)
    mapping_audit: CategoryMappingAudit
    overall: ConditionSliceMetrics
    per_class: dict[str, ClassEvalSummary]
    by_lighting: dict[str, ConditionSliceMetrics]
    by_environment: dict[str, ConditionSliceMetrics]


class ExDarkZeroShotSuiteReport(BaseModel):
    """Top-level Track 2A report distinguishing smoke subsets from full test evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    generated_at_utc: str
    started_at_utc: str
    finished_at_utc: str
    experiment_name: str
    git_commit_hash: str | None = None
    benchmark_freeze_version: str | None = None
    benchmark_freeze_manifest_sha256: str | None = None
    seed: int = Field(ge=0)
    evaluation_scope: EvaluationScope
    scope_notice: str
    split_source: SplitSource
    split_name: str
    annotations_json: str
    source_split_total_images: int = Field(ge=0)
    evaluated_images: int = Field(ge=0)
    subset_sampling_method: str
    model_provenance: ModelProvenance
    environment: dict[str, Any]
    inference_wall_seconds: float = Field(ge=0.0)
    total_wall_seconds: float = Field(ge=0.0)
    total_raw_predictions: int = Field(ge=0)
    total_mapped_12_predictions: int = Field(ge=0)
    filtered_unmapped_coco_predictions: int = Field(ge=0)
    runs: list[ExDarkZeroShotRunResult]

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=indent) + "\n"

    def save_json(self, path: str | Path, *, overwrite: bool = True) -> Path:
        return atomic_write_text(path, self.to_json(), overwrite=overwrite)

    def to_markdown(self) -> str:
        if self.evaluation_scope == "smoke_subset":
            scope_banner = (
                f"SMOKE TEST SUBSET ({self.evaluated_images} / "
                f"{self.source_split_total_images} images) — infrastructure verification only, "
                "NOT benchmark performance!"
            )
        else:
            scope_banner = (
                f"FULL SPLIT EVALUATION ({self.evaluated_images} / "
                f"{self.source_split_total_images} images)"
            )
        lines: list[str] = [
            "# ExDark Track 2A — Zero-Shot COCO-Pretrained Evaluation Report",
            "",
            f"> **Evaluation Scope:** {scope_banner}",
            "",
            f"- **Started / Finished UTC:** `{self.started_at_utc}` -> `{self.finished_at_utc}` "
            f"(inference={self.inference_wall_seconds:.2f}s, total={self.total_wall_seconds:.2f}s)",
            f"- **Git Commit:** `{self.git_commit_hash or 'unavailable'}`",
            f"- **Phase 1 Freeze:** `v{self.benchmark_freeze_version or 'unverified'}` "
            f"(sha256=`{self.benchmark_freeze_manifest_sha256 or 'none'}`)",
            f"- **Experiment / Seed:** `{self.experiment_name}` (seed={self.seed})",
            f"- **Split:** `{self.split_source}` / `{self.split_name}` (`{self.annotations_json}`)",
            f"- **Evaluated Images:** {self.evaluated_images} / {self.source_split_total_images} "
            f"(`{self.subset_sampling_method}`)",
            f"- **Detector:** `{self.model_provenance.architecture}` "
            f"(weights=`{self.model_provenance.weights_name}`, "
            f"head_out_features={self.model_provenance.classifier_out_features}, "
            f"coco_head_preserved=`{self.model_provenance.coco_head_preserved}`)",
            f"- **Device / Environment:** `{self.environment.get('resolved_device')}` "
            f"(gpu=`{self.environment.get('gpu_model') or 'none'}`) | "
            f"python `{self.environment.get('python_version')}` | "
            f"torch `{self.environment.get('torch_version')}` | "
            f"torchvision `{self.environment.get('torchvision_version')}` | "
            f"cuda=`{self.environment.get('cuda_version')}`",
            f"- **Predictions:** raw COCO={self.total_raw_predictions}, "
            f"mapped ExDark-12={self.total_mapped_12_predictions}, "
            f"filtered unmapped={self.filtered_unmapped_coco_predictions}",
            "",
            "## Protocol Summary Table",
            "",
            "| Protocol | Scope | Geometry | Images | GT Boxes | Mapped Preds | "
            "AP | AP50 | AP75 | AR@100 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for run in self.runs:
            ov = run.overall
            ap_s = f"{ov.defined_ap:.4f}" if ov.defined_ap is not None else "n/a (0 GT)"
            ap50_s = f"{ov.defined_ap50:.4f}" if ov.defined_ap50 is not None else "n/a"
            ap75_s = f"{ov.defined_ap75:.4f}" if ov.defined_ap75 is not None else "n/a"
            ar_s = f"{ov.defined_ar_100:.4f}" if ov.defined_ar_100 is not None else "n/a"
            lines.append(
                f"| `{run.protocol_id}` | `{run.class_scope}` | `{run.annotation_geometry}` | "
                f"{ov.num_images} | {ov.num_ground_truth} | "
                f"{ov.num_predictions} | {ap_s} | {ap50_s} | {ap75_s} | {ar_s} |"
            )

        for run in self.runs:
            m = run.overall.metrics
            ov_ap = (
                f"{run.overall.defined_ap:.4f}"
                if run.overall.defined_ap is not None
                else "n/a (0 GT)"
            )
            ov_ap50 = (
                f"{run.overall.defined_ap50:.4f}"
                if run.overall.defined_ap50 is not None
                else "n/a"
            )
            ov_ap75 = (
                f"{run.overall.defined_ap75:.4f}"
                if run.overall.defined_ap75 is not None
                else "n/a"
            )
            ov_ar100 = (
                f"{run.overall.defined_ar_100:.4f}"
                if run.overall.defined_ar_100 is not None
                else "n/a"
            )
            lines.extend(
                [
                    "",
                    f"## Detailed Breakdown: `{run.protocol_id}`",
                    "",
                    f"- **Category IDs Verified Equal:** "
                    f"`{run.mapping_audit.gt_and_prediction_ids_match}` "
                    f"({len(run.mapping_audit.active_coco_category_ids)} classes; "
                    f"excluded ambiguous={run.mapping_audit.excluded_ambiguous_classes or 'none'}, "
                    f"excluded GT boxes={run.mapping_audit.excluded_gt_annotation_count})",
                    f"- **Absent GT Categories Policy:** {run.overall.undefined_ap_policy}",
                    f"- **Raw OOB GT Boxes in Active Split:** {run.raw_out_of_bounds_boxes_in_gt}",
                    "- **Zero-GT Images / Zero-Pred Images:** "
                    f"{run.overall.images_with_zero_gt} / "
                    f"{run.overall.images_with_zero_predictions}",
                    f"- **Overall COCO:** AP={ov_ap}, AP50={ov_ap50}, AP75={ov_ap75}, "
                    f"AR@1={m.ar_1:.4f}, AR@10={m.ar_10:.4f}, AR@100={ov_ar100}",
                    "",
                    "### Per-Class AP & Counts",
                    "",
                    "| ExDark Class | COCO Class (ID) | GT Boxes | Predictions | AP |",
                    "|---|---|---:|---:|---:|",
                ]
            )
            for cls_sum in run.per_class.values():
                ap_str = f"{cls_sum.ap:.4f}" if cls_sum.ap is not None else "n/a (0 GT)"
                lines.append(
                    f"| `{cls_sum.exdark_name}` | `{cls_sum.coco_name}` ({cls_sum.coco_id}) | "
                    f"{cls_sum.gt_count} | {cls_sum.pred_count} | {ap_str} |"
                )

            if run.by_lighting:
                lines.extend(
                    [
                        "",
                        "### Per-Lighting Condition Breakdown",
                        "",
                        "| Lighting | Images | GT Boxes | Present GT Classes | "
                        "Preds | AP | AP50 | AR@100 |",
                        "|---|---:|---:|---:|---:|---:|---:|---:|",
                    ]
                )
                for cond_name, slice_m in run.by_lighting.items():
                    s_ap = (
                        f"{slice_m.defined_ap:.4f}"
                        if slice_m.defined_ap is not None
                        else "n/a (0 GT)"
                    )
                    s_50 = (
                        f"{slice_m.defined_ap50:.4f}"
                        if slice_m.defined_ap50 is not None
                        else "n/a"
                    )
                    s_ar = (
                        f"{slice_m.defined_ar_100:.4f}"
                        if slice_m.defined_ar_100 is not None
                        else "n/a"
                    )
                    total_c = len(slice_m.present_categories) + len(slice_m.absent_categories)
                    lines.append(
                        f"| `{cond_name}` | {slice_m.num_images} | "
                        f"{slice_m.num_ground_truth} | "
                        f"{len(slice_m.present_categories)}/{total_c} | "
                        f"{slice_m.num_predictions} | {s_ap} | {s_50} | {s_ar} |"
                    )

            if run.by_environment:
                lines.extend(
                    [
                        "",
                        "### Indoor vs. Outdoor Breakdown",
                        "",
                        "| Environment | Images | GT Boxes | Present GT Classes | "
                        "Preds | AP | AP50 | AR@100 |",
                        "|---|---:|---:|---:|---:|---:|---:|---:|",
                    ]
                )
                for env_name, slice_m in run.by_environment.items():
                    e_ap = (
                        f"{slice_m.defined_ap:.4f}"
                        if slice_m.defined_ap is not None
                        else "n/a (0 GT)"
                    )
                    e_50 = (
                        f"{slice_m.defined_ap50:.4f}"
                        if slice_m.defined_ap50 is not None
                        else "n/a"
                    )
                    e_ar = (
                        f"{slice_m.defined_ar_100:.4f}"
                        if slice_m.defined_ar_100 is not None
                        else "n/a"
                    )
                    total_c = len(slice_m.present_categories) + len(slice_m.absent_categories)
                    lines.append(
                        f"| `{env_name}` | {slice_m.num_images} | "
                        f"{slice_m.num_ground_truth} | "
                        f"{len(slice_m.present_categories)}/{total_c} | "
                        f"{slice_m.num_predictions} | {e_ap} | {e_50} | {e_ar} |"
                    )
        lines.append("")
        return "\n".join(lines) + "\n"

    def save_markdown(self, path: str | Path, *, overwrite: bool = True) -> Path:
        return atomic_write_text(path, self.to_markdown(), overwrite=overwrite)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _collect_git_commit_hash() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return None


def _read_freeze_info(freeze_path: Path | None) -> tuple[str | None, str | None]:
    if freeze_path is None or not freeze_path.exists() or not freeze_path.is_file():
        return None, None
    raw_bytes = freeze_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
        version = str(data.get("freeze_version")) if data.get("freeze_version") else None
    except Exception:
        version = None
    return version, sha


def _collect_runtime_environment(resolved_device: str) -> dict[str, Any]:
    cuda_available = False
    cuda_version: str | None = None
    gpu_model: str | None = None
    gpu_memory_gb: float | None = None
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        cuda_version = str(torch.version.cuda) if torch.version.cuda is not None else None
        if cuda_available and torch.cuda.device_count() > 0:
            gpu_model = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            gpu_memory_gb = round(float(props.total_memory) / (1024**3), 2)
    except Exception:
        pass
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_logical_cores": os.cpu_count(),
        "torch_version": _pkg_version("torch"),
        "torchvision_version": _pkg_version("torchvision"),
        "pycocotools_version": _pkg_version("pycocotools"),
        "resolved_device": resolved_device,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "gpu_model": gpu_model,
        "gpu_memory_gb": gpu_memory_gb,
    }


def build_coco_zeroshot_detector(
    model_config: ModelConfig,
    *,
    device: str = "auto",
) -> tuple[FasterRCNNDetector, ModelProvenance]:
    """Build Torchvision Faster R-CNN preserving its 91-slot COCO classification head."""
    if model_config.num_classes not in (None, COCO_TOTAL_MODEL_CLASSES):
        raise EvaluationError(
            f"Expected num_classes={COCO_TOTAL_MODEL_CLASSES} for COCO zero-shot head, "
            f"got {model_config.num_classes}."
        )
    enforced_cfg = model_config.model_copy(
        update={
            "num_classes": COCO_TOTAL_MODEL_CLASSES,
            "preserve_coco_head_if_compatible": True,
        }
    )
    detector = build_faster_rcnn_detector(
        enforced_cfg,
        num_classes=COCO_TOTAL_MODEL_CLASSES,
        device=device,
    )
    out_features = int(detector.module.roi_heads.box_predictor.cls_score.out_features)
    if out_features != COCO_TOTAL_MODEL_CLASSES:
        raise EvaluationError(
            f"Expected 91-slot COCO classifier head, found out_features={out_features}."
        )
    weights_name = (
        "random_init_smoke_only"
        if not enforced_cfg.pretrained
        else (
            "FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1"
            if enforced_cfg.architecture == "fasterrcnn_resnet50_fpn_v2"
            else "FasterRCNN_ResNet50_FPN_Weights.COCO_V1"
        )
    )
    provenance = ModelProvenance(
        architecture=enforced_cfg.architecture,
        pretrained=enforced_cfg.pretrained,
        weights_name=weights_name,
        num_classes=COCO_TOTAL_MODEL_CLASSES,
        coco_head_preserved=True,
        classifier_out_features=out_features,
        head_replaced=False,
        box_score_thresh=enforced_cfg.box_score_thresh,
        box_nms_thresh=enforced_cfg.box_nms_thresh,
        box_detections_per_img=enforced_cfg.box_detections_per_img,
    )
    return detector, provenance


def select_stratified_image_ids(
    raw_coco: Mapping[str, Any],
    *,
    max_images: int | None,
    seed: int = 42,
) -> tuple[list[int], str]:
    """Select all images or a deterministic class/lighting-balanced subset for smoke tests."""
    images = sorted(raw_coco.get("images", []), key=lambda im: int(im["id"]))
    if max_images is None or max_images >= len(images):
        return [int(im["id"]) for im in images], "complete_split"

    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for im in images:
        meta = im.get("exdark_meta") or {}
        cls_name = str(meta.get("primary_class_name") or Path(str(im["file_name"])).parent.name)
        lighting = str(meta.get("lighting_name") or "Unspecified")
        buckets[(cls_name, lighting)].append(int(im["id"]))

    rng = np.random.default_rng(derive_seed("exdark_zeroshot_smoke_subset", seed, max_images))
    keys = sorted(buckets)
    for k in keys:
        arr = buckets[k]
        if len(arr) > 1:
            perm = rng.permutation(len(arr))
            buckets[k] = [arr[int(idx)] for idx in perm]

    # Round-robin across (class, lighting) strata so smoke subsets hit many conditions/classes
    selected: list[int] = []
    pointers = {k: 0 for k in keys}
    key_order = [keys[int(i)] for i in rng.permutation(len(keys))]
    while len(selected) < max_images:
        progressed = False
        for k in key_order:
            pos = pointers[k]
            if pos < len(buckets[k]):
                selected.append(buckets[k][pos])
                pointers[k] += 1
                progressed = True
                if len(selected) >= max_images:
                    break
        if not progressed:
            break
    selected.sort()
    return selected, f"deterministic_stratified_smoke_subset(n={len(selected)}, seed={seed})"


def project_coco_json_to_exdark_coco_space(
    raw_coco: Mapping[str, Any],
    *,
    selected_image_ids: Sequence[int],
    exclude_ambiguous: bool,
    annotation_geometry: AnnotationGeometryMode,
    raw_records_by_relpath: Mapping[str, ExDarkImageRecord] | None = None,
    min_box_area: float = 1.0,
) -> tuple[dict[str, Any], CategoryMapping, CategoryMappingAudit, int]:
    """Project frozen ExDark COCO JSON into active COCO 91-slot category IDs."""
    selected_set = {int(i) for i in selected_image_ids}
    selected_images = [
        dict(im) for im in raw_coco.get("images", []) if int(im["id"]) in selected_set
    ]
    selected_images.sort(key=lambda im: int(im["id"]))

    coco_mapping = build_exdark_category_mapping(
        label_space="coco", exclude_ambiguous=exclude_ambiguous
    )
    active_ids = sorted(coco_mapping.cat_id_to_label.keys())
    excluded_ambiguous = (
        sorted(spec.exdark_name for spec in EXDARK_TO_COCO_BY_NAME.values() if spec.is_ambiguous)
        if exclude_ambiguous
        else []
    )

    src_cat_to_spec = {}
    for cat in raw_coco.get("categories", []):
        cat_id = int(cat["id"])
        cat_name = str(cat["name"]).strip().lower()
        exdark_name = _COCO_NAME_TO_EXDARK_NAME.get(cat_name)
        if exdark_name is None:
            raise EvaluationError(
                f"Unrecognized category {cat!r} in COCO annotations; refusing silent fallback."
            )
        src_cat_to_spec[cat_id] = EXDARK_TO_COCO_BY_NAME[exdark_name]

    projected_anns: list[dict[str, Any]] = []
    excluded_gt_count = 0
    raw_oob_count = 0

    if annotation_geometry == "clipped":
        ann_id_counter = 1
        for ann in raw_coco.get("annotations", []):
            img_id = int(ann["image_id"])
            if img_id not in selected_set:
                continue
            src_cat_id = int(ann["category_id"])
            if src_cat_id not in src_cat_to_spec:
                raise EvaluationError(f"Annotation references unknown category_id={src_cat_id}.")
            spec = src_cat_to_spec[src_cat_id]
            if exclude_ambiguous and spec.is_ambiguous:
                excluded_gt_count += 1
                continue
            new_ann = dict(ann)
            new_ann["id"] = ann_id_counter
            new_ann["category_id"] = spec.coco_id
            projected_anns.append(new_ann)
            ann_id_counter += 1
    else:
        if raw_records_by_relpath is None:
            raise EvaluationError(
                "annotation_geometry='raw' requires raw ExDark bbGt records (exdark_root)."
            )
        ann_id_counter = 1
        for im in selected_images:
            rel_path = str(im["file_name"]).replace("\\", "/")
            if rel_path not in raw_records_by_relpath:
                raise EvaluationError(
                    f"Split image '{rel_path}' missing from raw ExDark discovery records."
                )
            rec = raw_records_by_relpath[rel_path]
            for box in rec.boxes:
                if box.width <= 0.0 or box.height <= 0.0:
                    continue
                if box.width * box.height < min_box_area:
                    continue
                if box.canonical_class_name not in EXDARK_TO_COCO_BY_NAME:
                    raise EvaluationError(f"Unknown ExDark box class '{box.canonical_class_name}'.")
                spec = EXDARK_TO_COCO_BY_NAME[box.canonical_class_name]
                if box.clipped_from_bounds:
                    raw_oob_count += 1
                if exclude_ambiguous and spec.is_ambiguous:
                    excluded_gt_count += 1
                    continue
                projected_anns.append(
                    {
                        "id": ann_id_counter,
                        "image_id": int(im["id"]),
                        "category_id": spec.coco_id,
                        "bbox": [
                            float(box.left),
                            float(box.top),
                            float(box.width),
                            float(box.height),
                        ],
                        "area": float(box.width * box.height),
                        "iscrowd": 0,
                    }
                )
                ann_id_counter += 1

    gt_cat_ids = sorted({int(a["category_id"]) for a in projected_anns})
    pred_allowed_ids = sorted(coco_mapping.label_to_cat_id.keys())
    if not set(gt_cat_ids).issubset(set(pred_allowed_ids)):
        raise EvaluationError(
            f"Projected GT category IDs {gt_cat_ids} exceed allowed prediction IDs "
            f"{pred_allowed_ids}."
        )

    projected_coco: dict[str, Any] = {
        "info": dict(raw_coco.get("info", {})),
        "licenses": list(raw_coco.get("licenses", [])),
        "images": selected_images,
        "annotations": projected_anns,
        "categories": coco_mapping.coco_categories,
    }
    ids_match = (
        set(gt_cat_ids).issubset(set(active_ids)) and active_ids == pred_allowed_ids
    )
    audit = CategoryMappingAudit(
        class_scope="strict_10" if exclude_ambiguous else "all_12",
        exclude_ambiguous=exclude_ambiguous,
        excluded_ambiguous_classes=excluded_ambiguous,
        active_coco_category_ids=active_ids,
        active_coco_category_names=[coco_mapping.label_to_name[cid] for cid in active_ids],
        gt_category_ids_verified=gt_cat_ids,
        prediction_allowed_ids_verified=pred_allowed_ids,
        gt_and_prediction_ids_match=ids_match,
        excluded_gt_annotation_count=excluded_gt_count,
    )
    return projected_coco, coco_mapping, audit, raw_oob_count


def _evaluate_slice(
    slice_name: str,
    *,
    slice_image_ids: Sequence[int],
    gt_coco: Mapping[str, Any],
    predictions_by_img_id: Mapping[int, dict[str, Any]],
    category_mapping: CategoryMapping,
) -> ConditionSliceMetrics:
    slice_id_set = {int(i) for i in slice_image_ids}
    slice_images = [im for im in gt_coco["images"] if int(im["id"]) in slice_id_set]
    slice_anns = [ann for ann in gt_coco["annotations"] if int(ann["image_id"]) in slice_id_set]
    slice_gt = {
        "info": gt_coco.get("info", {}),
        "licenses": gt_coco.get("licenses", []),
        "images": slice_images,
        "annotations": slice_anns,
        "categories": gt_coco["categories"],
    }
    slice_preds = [
        predictions_by_img_id[int(i)]
        for i in sorted(slice_id_set)
        if int(i) in predictions_by_img_id
    ]

    ann_counts_per_img = Counter(int(a["image_id"]) for a in slice_anns)
    zero_gt_imgs = sum(1 for i in slice_id_set if ann_counts_per_img[i] == 0)
    zero_pred_imgs = sum(1 for p in slice_preds if len(p["boxes"]) == 0)

    gt_cat_counts = Counter(int(a["category_id"]) for a in slice_anns)
    present_cats = [
        category_mapping.label_to_name[cid]
        for cid in sorted(category_mapping.label_to_name)
        if gt_cat_counts[cid] > 0
    ]
    absent_cats = [
        category_mapping.label_to_name[cid]
        for cid in sorted(category_mapping.label_to_name)
        if gt_cat_counts[cid] == 0
    ]

    metrics = evaluate_coco_detections(
        slice_gt,
        slice_preds,
        category_mapping=category_mapping,
        image_ids=sorted(slice_id_set),
    )
    has_gt = len(slice_anns) > 0
    per_class_defined: dict[str, float | None] = {}
    for cid in sorted(category_mapping.label_to_name):
        cname = category_mapping.label_to_name[cid]
        if gt_cat_counts[cid] > 0:
            per_class_defined[cname] = float(metrics.per_class_ap.get(cname, 0.0))
        else:
            per_class_defined[cname] = None

    return ConditionSliceMetrics(
        slice_name=slice_name,
        num_images=len(slice_id_set),
        num_ground_truth=len(slice_anns),
        num_predictions=metrics.num_predictions,
        images_with_zero_gt=zero_gt_imgs,
        images_with_zero_predictions=zero_pred_imgs,
        present_categories=present_cats,
        absent_categories=absent_cats,
        defined_ap=float(metrics.ap) if has_gt else None,
        defined_ap50=float(metrics.ap50) if has_gt else None,
        defined_ap75=float(metrics.ap75) if has_gt else None,
        defined_ar_100=float(metrics.ar_100) if has_gt else None,
        per_class_ap_defined=per_class_defined,
        metrics=metrics,
    )


def _build_per_class_summaries(
    gt_coco: Mapping[str, Any],
    predictions: Sequence[dict[str, Any]],
    *,
    category_mapping: CategoryMapping,
    overall_metrics: CocoDetectionMetrics,
) -> dict[str, ClassEvalSummary]:
    gt_counts = Counter(int(ann["category_id"]) for ann in gt_coco["annotations"])
    pred_counts: Counter[int] = Counter()
    for pred in predictions:
        labels = pred["labels"]
        vals = labels.tolist() if hasattr(labels, "tolist") else list(labels)
        pred_counts.update(int(x) for x in vals)

    coco_id_to_exdark = {
        spec.coco_id: spec.exdark_name for spec in EXDARK_TO_COCO_BY_NAME.values()
    }
    summaries: dict[str, ClassEvalSummary] = {}
    for coco_id in sorted(category_mapping.label_to_name):
        coco_name = category_mapping.label_to_name[coco_id]
        exdark_name = coco_id_to_exdark[coco_id]
        gt_cnt = int(gt_counts[coco_id])
        summaries[exdark_name] = ClassEvalSummary(
            coco_id=coco_id,
            coco_name=coco_name,
            exdark_name=exdark_name,
            gt_count=gt_cnt,
            pred_count=int(pred_counts[coco_id]),
            gt_present=gt_cnt > 0,
            ap=(overall_metrics.per_class_ap.get(coco_name) if gt_cnt > 0 else None),
        )
    return summaries


def _resolve_modes(
    config: ExDarkZeroShotEvalConfig,
) -> list[tuple[ClassScopeMode, AnnotationGeometryMode]]:
    scopes: list[ClassScopeMode] = (
        ["all_12", "strict_10"] if config.class_scope == "both" else [config.class_scope]
    )
    geoms: list[AnnotationGeometryMode] = (
        ["clipped", "raw"]
        if config.annotation_geometry == "both"
        else [config.annotation_geometry]
    )
    return [(s, g) for s in scopes for g in geoms]


def evaluate_exdark_zeroshot(
    config: ExDarkZeroShotEvalConfig,
    *,
    detector_override: BaseDetectorAdapter | None = None,
    provenance_override: ModelProvenance | None = None,
) -> ExDarkZeroShotSuiteReport:
    """Run Track 2A zero-shot COCO-pretrained evaluation with full condition breakdowns."""
    import torch

    torch_mod: Any = torch
    started_at_utc = utc_timestamp_iso()
    run_wall_t0 = time.perf_counter()
    set_global_seed(config.seed, deterministic=True)
    raw_coco = json.loads(Path(config.annotations_json).read_text(encoding="utf-8"))
    source_total = len(raw_coco.get("images", []))
    selected_ids, sampling_method = select_stratified_image_ids(
        raw_coco, max_images=config.max_images, seed=config.subset_seed
    )
    eval_scope: EvaluationScope = (
        "smoke_subset" if len(selected_ids) < source_total else "full_split"
    )

    raw_records_by_relpath: dict[str, ExDarkImageRecord] | None = None
    if config.annotation_geometry in ("raw", "both"):
        if config.exdark_root is None:
            raise EvaluationError("exdark_root is required for raw annotation evaluation.")
        discovery = discover_exdark_dataset(config.exdark_root)
        raw_records_by_relpath = {r.relative_path: r for r in discovery.records}

    # Build temporary filtered COCO dict containing only selected images for inference
    selected_set = set(selected_ids)
    eval_subset_coco = {
        "info": raw_coco.get("info", {}),
        "licenses": raw_coco.get("licenses", []),
        "images": sorted(
            [im for im in raw_coco.get("images", []) if int(im["id"]) in selected_set],
            key=lambda im: int(im["id"]),
        ),
        "annotations": [
            ann for ann in raw_coco.get("annotations", []) if int(ann["image_id"]) in selected_set
        ],
        "categories": raw_coco.get("categories", []),
    }
    subset_json_tmp = config.output_dir / ".eval_subset_cache.json"
    config.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(subset_json_tmp, json.dumps(eval_subset_coco), overwrite=True)
    try:
        dataset = CocoDetectionDataset(
            config.images_dir,
            subset_json_tmp,
            transforms=build_default_transforms(train=False),
            filter_empty_targets=False,
        )
    finally:
        subset_json_tmp.unlink(missing_ok=True)

    loader = torch_mod.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=detection_collate_fn,
        worker_init_fn=seed_worker,
    )

    if detector_override is not None:
        detector = detector_override
        provenance = provenance_override or ModelProvenance(
            architecture=detector.model_name,
            pretrained=config.model.pretrained,
            weights_name="custom_test_detector",
            num_classes=detector.num_classes,
            coco_head_preserved=detector.num_classes == COCO_TOTAL_MODEL_CLASSES,
            classifier_out_features=detector.num_classes,
            head_replaced=False,
            box_score_thresh=config.model.box_score_thresh,
            box_nms_thresh=config.model.box_nms_thresh,
            box_detections_per_img=config.model.box_detections_per_img,
        )
    else:
        detector, provenance = build_coco_zeroshot_detector(config.model, device=config.device)

    # Single inference pass in eval() + no_grad()
    raw_predictions: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    if hasattr(detector.module, "eval"):
        detector.module.eval()
    with torch.no_grad():
        for images, targets in loader:
            outputs = detector.predict(images)
            for out, tgt in zip(outputs, targets, strict=True):
                raw_img_id = tgt["image_id"]
                img_id = (
                    int(raw_img_id.item()) if hasattr(raw_img_id, "item") else int(raw_img_id)
                )
                raw_predictions.append(
                    {
                        "image_id": img_id,
                        "boxes": out["boxes"].detach().cpu(),
                        "scores": out["scores"].detach().cpu(),
                        "labels": out["labels"].detach().cpu(),
                    }
                )
    inference_seconds = time.perf_counter() - t0

    # Pre-filter to ExDark-12 COCO IDs cleanly for summary stats and disk export
    mapping_12 = build_exdark_category_mapping(label_space="coco", exclude_ambiguous=False)
    mapped_12_preds = filter_coco_predictions_to_mapped(raw_predictions, mapping_12)
    total_raw_preds = sum(len(p["boxes"]) for p in raw_predictions)
    total_mapped_12 = sum(len(p["boxes"]) for p in mapped_12_preds)

    # Metadata grouping lookups
    img_meta_by_id: dict[int, dict[str, Any]] = {}
    lighting_groups: dict[str, list[int]] = defaultdict(list)
    env_groups: dict[str, list[int]] = defaultdict(list)
    for im in eval_subset_coco["images"]:
        iid = int(im["id"])
        meta = dict(im.get("exdark_meta") or {})
        lighting = str(meta.get("lighting_name") or "Unspecified")
        env_name = str(meta.get("environment_name") or "Unspecified")
        img_meta_by_id[iid] = {
            "file_name": str(im["file_name"]),
            "lighting_name": lighting,
            "environment_name": env_name,
        }
        lighting_groups[lighting].append(iid)
        env_groups[env_name].append(iid)

    run_results: list[ExDarkZeroShotRunResult] = []
    for class_scope, geom in _resolve_modes(config):
        excl_ambig = class_scope == "strict_10"
        projected_gt, active_mapping, mapping_audit, raw_oob_cnt = (
            project_coco_json_to_exdark_coco_space(
                eval_subset_coco,
                selected_image_ids=selected_ids,
                exclude_ambiguous=excl_ambig,
                annotation_geometry=geom,
                raw_records_by_relpath=raw_records_by_relpath,
                min_box_area=1.0,
            )
        )
        filtered_preds = filter_coco_predictions_to_mapped(raw_predictions, active_mapping)
        preds_by_id = {int(p["image_id"]): p for p in filtered_preds}

        overall_slice = _evaluate_slice(
            "overall",
            slice_image_ids=selected_ids,
            gt_coco=projected_gt,
            predictions_by_img_id=preds_by_id,
            category_mapping=active_mapping,
        )
        per_class = _build_per_class_summaries(
            projected_gt,
            filtered_preds,
            category_mapping=active_mapping,
            overall_metrics=overall_slice.metrics,
        )
        by_lighting = {
            cond: _evaluate_slice(
                cond,
                slice_image_ids=ids,
                gt_coco=projected_gt,
                predictions_by_img_id=preds_by_id,
                category_mapping=active_mapping,
            )
            for cond, ids in sorted(lighting_groups.items())
        }
        by_env = {
            env_name: _evaluate_slice(
                env_name,
                slice_image_ids=ids,
                gt_coco=projected_gt,
                predictions_by_img_id=preds_by_id,
                category_mapping=active_mapping,
            )
            for env_name, ids in sorted(env_groups.items())
        }

        run_results.append(
            ExDarkZeroShotRunResult(
                protocol_id=f"{config.split_source}_{config.split_name}_{class_scope}_{geom}",
                class_scope=class_scope,
                annotation_geometry=geom,
                raw_out_of_bounds_boxes_in_gt=raw_oob_cnt,
                mapping_audit=mapping_audit,
                overall=overall_slice,
                per_class=per_class,
                by_lighting=by_lighting,
                by_environment=by_env,
            )
        )

    finished_at_utc = utc_timestamp_iso()
    total_wall_seconds = time.perf_counter() - run_wall_t0
    freeze_ver, freeze_sha = _read_freeze_info(config.benchmark_freeze_manifest)
    scope_notice = (
        f"SMOKE TEST SUBSET ({len(selected_ids)}/{source_total} images): validates end-to-end "
        "91-slot COCO inference, category ID mapping, and disaggregated reporting; not a "
        "scientifically valid benchmark AP score."
        if eval_scope == "smoke_subset"
        else f"FULL SPLIT EVALUATION ({len(selected_ids)}/{source_total} images)."
    )
    report = ExDarkZeroShotSuiteReport(
        generated_at_utc=finished_at_utc,
        started_at_utc=started_at_utc,
        finished_at_utc=finished_at_utc,
        experiment_name=config.experiment_name,
        git_commit_hash=_collect_git_commit_hash(),
        benchmark_freeze_version=freeze_ver,
        benchmark_freeze_manifest_sha256=freeze_sha,
        seed=config.seed,
        evaluation_scope=eval_scope,
        scope_notice=scope_notice,
        split_source=config.split_source,
        split_name=config.split_name,
        annotations_json=str(config.annotations_json),
        source_split_total_images=source_total,
        evaluated_images=len(selected_ids),
        subset_sampling_method=sampling_method,
        model_provenance=provenance,
        environment=_collect_runtime_environment(str(detector.device)),
        inference_wall_seconds=round(inference_seconds, 4),
        total_wall_seconds=round(total_wall_seconds, 4),
        total_raw_predictions=total_raw_preds,
        total_mapped_12_predictions=total_mapped_12,
        filtered_unmapped_coco_predictions=total_raw_preds - total_mapped_12,
        runs=run_results,
    )

    out_dir = config.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    save_zeroshot_config(config, out_dir / "zeroshot_config.json", overwrite=config.overwrite)
    report.save_json(out_dir / "zeroshot_eval_report.json", overwrite=config.overwrite)
    report.save_markdown(out_dir / "zeroshot_eval_report.md", overwrite=config.overwrite)

    if config.save_predictions:
        raw_cnt_by_id = {int(p["image_id"]): len(p["boxes"]) for p in raw_predictions}
        lines: list[str] = []
        for pred in mapped_12_preds:
            iid = int(pred["image_id"])
            meta = img_meta_by_id.get(iid, {})
            lbls = [int(x) for x in pred["labels"].tolist()]
            boxes_out = [
                [round(float(c), 3) for c in row] for row in pred["boxes"].tolist()
            ]
            rec = {
                "image_id": iid,
                "file_name": meta.get("file_name"),
                "lighting_name": meta.get("lighting_name"),
                "environment_name": meta.get("environment_name"),
                "raw_prediction_count": raw_cnt_by_id.get(iid, 0),
                "mapped_prediction_count": len(lbls),
                "boxes_xyxy": boxes_out,
                "scores": [round(float(s), 6) for s in pred["scores"].tolist()],
                "coco_category_ids": lbls,
                "coco_category_names": [mapping_12.label_to_name[c] for c in lbls],
            }
            lines.append(json.dumps(rec))
        atomic_write_text(
            out_dir / "predictions.jsonl",
            "\n".join(lines) + ("\n" if lines else ""),
            overwrite=config.overwrite,
        )

    return report


__all__ = [
    "AnnotationGeometryMode",
    "AnnotationGeometryRun",
    "CategoryMappingAudit",
    "ClassEvalSummary",
    "ClassScopeMode",
    "ClassScopeRun",
    "ConditionSliceMetrics",
    "EvaluationScope",
    "ExDarkZeroShotEvalConfig",
    "ExDarkZeroShotRunResult",
    "ExDarkZeroShotSuiteReport",
    "ModelProvenance",
    "SplitSource",
    "build_coco_zeroshot_detector",
    "evaluate_exdark_zeroshot",
    "load_zeroshot_config",
    "project_coco_json_to_exdark_coco_space",
    "save_zeroshot_config",
    "select_stratified_image_ids",
]
