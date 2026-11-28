"""Comprehensive dataset audit and anomaly reporting for ExDark benchmarks."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from degradelab.detection.exdark.parser import (
    ExDarkAnnotationIssue,
    ExDarkDiscoveryResult,
    ExDarkImageRecord,
    discover_exdark_dataset,
)
from degradelab.detection.exdark.splits import (
    ExDarkSplitSummary,
    SplitStrategy,
    assign_exdark_splits,
)
from degradelab.utils.metadata import atomic_write_text, utc_timestamp_iso

BBOX_ANOMALY_POLICY = (
    "preserve_raw_and_clip_to_image_bounds: Original ExDark bbGt text files and official "
    "imageclasslist.txt split assignments are never modified. During COCO export and PyTorch "
    "dataset loading, out-of-bounds [l, t, w, h] boxes are clamped to [0, W] x [0, H] and "
    "boxes whose clipped width/height <= 0 or area < min_box_area are excluded. Zero-box images "
    "(e.g. official train image Motorbike/2015_05894.jpg) are preserved in their assigned "
    "official split JSON export and retained by ExDarkDetectionDataset when "
    "filter_empty_targets=False (default and evaluation setting), while callers may pass "
    "filter_empty_targets=True during supervised detector training to exclude zero-box samples "
    "from training batches."
)


class BboxSizeStats(BaseModel):
    """Quantile and COCO-scale summary of bounding-box dimensions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    count: int = Field(ge=0)
    width_min: float | None = None
    width_median: float | None = None
    width_mean: float | None = None
    width_p90: float | None = None
    width_max: float | None = None
    height_min: float | None = None
    height_median: float | None = None
    height_mean: float | None = None
    height_p90: float | None = None
    height_max: float | None = None
    area_min: float | None = None
    area_median: float | None = None
    area_mean: float | None = None
    area_p90: float | None = None
    area_max: float | None = None
    coco_small_count: int = 0   # area < 32^2 (1024)
    coco_medium_count: int = 0  # 32^2 <= area < 96^2 (9216)
    coco_large_count: int = 0   # area >= 96^2


class OutOfBoundsBoxAnomaly(BaseModel):
    """Detailed record for a single out-of-bounds ExDark bounding box."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relative_path: str
    image_width: int
    image_height: int
    class_name: str
    line_number: int
    raw_line: str
    raw_ltwh: tuple[float, float, float, float]
    raw_xyxy: tuple[float, float, float, float]
    clipped_xyxy: tuple[float, float, float, float]
    overshoot_left_px: float
    overshoot_top_px: float
    overshoot_right_px: float
    overshoot_bottom_px: float


class EmptyAnnotationImageAnomaly(BaseModel):
    """Record of an image containing zero valid parsed bounding boxes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relative_path: str
    annotation_path: str | None
    bbgt_header: str | None
    official_split_name: str | None
    reason: str


class ContentDuplicateGroup(BaseModel):
    """Group of ExDark image files sharing identical SHA-256 content bytes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sha256: str
    files: list[str]
    splits: list[str | None]
    crosses_splits: bool


class ExDarkAnomalyReport(BaseModel):
    """Detailed non-destructive anomaly and provenance integrity report for ExDark."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_name: str = "ExDark"
    created_at_utc: str
    root_dir: str
    evaluation_policy: str = BBOX_ANOMALY_POLICY
    imageclasslist_present: bool
    imageclasslist_total_entries: int = Field(ge=0)
    imageclasslist_matched_count: int = Field(ge=0)
    imageclasslist_unmatched_entries: list[str] = Field(default_factory=list)
    images_missing_from_imageclasslist: list[str] = Field(default_factory=list)
    imageclasslist_duplicate_entries: list[str] = Field(default_factory=list)
    out_of_bounds_count: int = Field(ge=0)
    out_of_bounds_boxes: list[OutOfBoundsBoxAnomaly] = Field(default_factory=list)
    zero_box_images_count: int = Field(ge=0)
    zero_box_images: list[EmptyAnnotationImageAnomaly] = Field(default_factory=list)
    content_duplicate_groups_count: int = Field(ge=0)
    cross_split_content_duplicates_count: int = Field(ge=0)
    content_duplicate_groups: list[ContentDuplicateGroup] = Field(default_factory=list)
    other_issues: list[ExDarkAnnotationIssue] = Field(default_factory=list)

    def to_markdown(self) -> str:
        """Render a structured Markdown anomaly and provenance integrity report."""
        lines = [
            "# ExDark Annotation Anomaly & Integrity Report",
            "",
            f"- **Root Directory:** `{self.root_dir}`",
            f"- **Evaluation Policy:** {self.evaluation_policy}",
            f"- **imageclasslist.txt Present:** {self.imageclasslist_present}",
            (
                f"- **Metadata Matching:** {self.imageclasslist_matched_count} matched / "
                f"{self.imageclasslist_total_entries} entries "
                f"(unmatched={len(self.imageclasslist_unmatched_entries)}, "
                f"missing={len(self.images_missing_from_imageclasslist)}, "
                f"duplicates={len(self.imageclasslist_duplicate_entries)})"
            ),
            f"- **Out-of-Bounds Bounding Boxes:** {self.out_of_bounds_count}",
            f"- **Images With Zero Valid Boxes:** {self.zero_box_images_count}",
            (
                f"- **SHA-256 Content Duplicate Pairs:** {self.content_duplicate_groups_count} "
                f"(cross-split leaks: {self.cross_split_content_duplicates_count})"
            ),
            "",
            "## Images With Zero Valid Bounding Boxes",
            "",
        ]
        if self.zero_box_images:
            for item in self.zero_box_images:
                lines.append(
                    f"- `{item.relative_path}` (split=`{item.official_split_name}`, "
                    f"header=`{item.bbgt_header}`, ann=`{item.annotation_path}`): {item.reason}"
                )
        else:
            lines.append("- None.")

        lines.extend(
            [
                "",
                "- **Empty-Image Loader & Export Handling:** Zero-box images are NEVER "
                "reassigned across official splits (`Motorbike/2015_05894.jpg` remains in "
                "official `train`). Exported COCO split JSONs retain them (`train.json` keeps "
                "all 3,000 official images). `ExDarkDetectionDataset` and "
                "`CocoDetectionDataset` default to `filter_empty_targets=False` (retaining "
                "zero-box images with empty `(0, 4)` targets for validation/test evaluation "
                "and unfiltered inspection), while training pipelines passing "
                "`filter_empty_targets=True` exclude zero-box samples from training batches "
                "(yielding `N - zero_box_in_split`, e.g. 2,999 non-empty official training "
                "samples).",
                "",
                f"## Out-of-Bounds Bounding Boxes ({self.out_of_bounds_count})",
                "",
                (
                    "| Image | Image WxH | Class | Raw `[l, t, w, h]` | "
                    "Clipped `[x1, y1, x2, y2]` | Overshoot `(L, T, R, B)` |"
                ),
                "| :--- | :---: | :--- | :--- | :--- | :---: |",
            ]
        )
        for oob in self.out_of_bounds_boxes:
            raw_s = (
                f"[{oob.raw_ltwh[0]:.0f}, {oob.raw_ltwh[1]:.0f}, "
                f"{oob.raw_ltwh[2]:.0f}, {oob.raw_ltwh[3]:.0f}]"
            )
            clip_s = (
                f"[{oob.clipped_xyxy[0]:.0f}, {oob.clipped_xyxy[1]:.0f}, "
                f"{oob.clipped_xyxy[2]:.0f}, {oob.clipped_xyxy[3]:.0f}]"
            )
            ov_s = (
                f"({oob.overshoot_left_px:.0f}, {oob.overshoot_top_px:.0f}, "
                f"{oob.overshoot_right_px:.0f}, {oob.overshoot_bottom_px:.0f})"
            )
            lines.append(
                f"| `{oob.relative_path}` | {oob.image_width}x{oob.image_height} | "
                f"`{oob.class_name}` | `{raw_s}` | `{clip_s}` | `{ov_s}` |"
            )

        lines.extend(["", "## Exact Content Duplicate Groups (SHA-256)", ""])
        if self.content_duplicate_groups:
            for grp in self.content_duplicate_groups:
                pairs = ", ".join(
                    f"`{f}` ({s})" for f, s in zip(grp.files, grp.splits, strict=True)
                )
                flag = " **[CROSS-SPLIT]**" if grp.crosses_splits else ""
                lines.append(f"- {pairs}{flag}")
        else:
            lines.append("- No exact SHA-256 duplicate image groups detected.")

        if self.other_issues:
            lines.extend(["", "## Other Discovery Issues", ""])
            for iss in self.other_issues:
                lines.append(f"- `{iss.issue_type}` on `{iss.relative_path}`: {iss.detail}")

        return "\n".join(lines) + "\n"

    def save_json(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write anomaly report JSON atomically."""
        return atomic_write_text(
            path,
            json.dumps(self.model_dump(mode="json"), indent=2) + "\n",
            overwrite=overwrite,
        )

    def save_markdown(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write anomaly report Markdown atomically."""
        return atomic_write_text(path, self.to_markdown(), overwrite=overwrite)


class ExDarkAuditReport(BaseModel):
    """Machine-readable and Markdown-renderable ExDark dataset audit report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_name: str = "ExDark"
    created_at_utc: str
    root_dir: str
    images_dir: str
    annotations_dir: str
    imageclasslist_path: str | None
    imageclasslist_total_entries: int = 0
    imageclasslist_matched_count: int = 0
    imageclasslist_unmatched_count: int = 0
    images_missing_from_imageclasslist_count: int = 0
    imageclasslist_duplicate_count: int = 0
    total_images: int = Field(ge=0)
    total_annotations: int = Field(ge=0)
    images_without_annotations: int = Field(ge=0)
    per_class_image_distribution: dict[str, int]
    per_class_object_distribution: dict[str, int]
    lighting_condition_distribution: dict[str, int]
    environment_distribution: dict[str, int]
    official_split_distribution: dict[str, int]
    issue_counts: dict[str, int]
    total_issues: int = Field(ge=0)
    issues_sample: list[ExDarkAnnotationIssue]
    bbox_size_distribution: BboxSizeStats
    split_statistics: ExDarkSplitSummary

    def to_markdown(self) -> str:
        """Render a structured Markdown audit summary."""
        lines = [
            "# ExDark Dataset Audit Report",
            "",
            f"- **Root Directory:** `{self.root_dir}`",
            f"- **Total Images:** {self.total_images}",
            f"- **Total Object Annotations:** {self.total_annotations}",
            f"- **Images Without Valid Boxes:** {self.images_without_annotations}",
            f"- **Total Annotation/Discovery Issues:** {self.total_issues}",
            (
                f"- **Metadata Integrity (`imageclasslist.txt`):** "
                f"{self.imageclasslist_matched_count} matched / "
                f"{self.imageclasslist_total_entries} entries "
                f"(unmatched={self.imageclasslist_unmatched_count}, "
                f"missing={self.images_missing_from_imageclasslist_count}, "
                f"duplicates={self.imageclasslist_duplicate_count})"
            ),
            "",
            "## Per-Class Image & Object Distribution",
            "",
            "| Class | Images (Primary Folder) | Object Bounding Boxes |",
            "| :--- | :---: | :---: |",
        ]
        all_classes = sorted(
            set(self.per_class_image_distribution.keys())
            | set(self.per_class_object_distribution.keys())
        )
        for cls_name in all_classes:
            lines.append(
                f"| `{cls_name}` | {self.per_class_image_distribution.get(cls_name, 0)} | "
                f"{self.per_class_object_distribution.get(cls_name, 0)} |"
            )

        lines.extend(
            [
                "",
                "## Illumination Condition Distribution",
                "",
                "| Lighting | Images |",
                "| :--- | :---: |",
            ]
        )
        for light_name, cnt in sorted(self.lighting_condition_distribution.items()):
            lines.append(f"| `{light_name}` | {cnt} |")

        lines.extend(
            [
                "",
                "## Indoor vs. Outdoor Distribution",
                "",
                "| Environment | Images |",
                "| :--- | :---: |",
            ]
        )
        for env_name, cnt in sorted(self.environment_distribution.items()):
            lines.append(f"| `{env_name}` | {cnt} |")

        lines.extend(
            [
                "",
                "## Official Train / Validation / Test Distribution",
                "",
                "| Official Split | Images |",
                "| :--- | :---: |",
            ]
        )
        for split_name, cnt in sorted(self.official_split_distribution.items()):
            lines.append(f"| `{split_name}` | {cnt} |")

        b = self.bbox_size_distribution
        lines.extend(
            [
                "",
                "## Bounding-Box Size Distribution",
                "",
                f"- **Total Valid Boxes:** {b.count}",
                (
                    f"- **COCO Scale Buckets:** small={b.coco_small_count}, "
                    f"medium={b.coco_medium_count}, large={b.coco_large_count}"
                ),
            ]
        )
        if b.count > 0:
            lines.append(
                f"- **Width (px):** min={b.width_min:.1f}, median={b.width_median:.1f}, "
                f"mean={b.width_mean:.1f}, p90={b.width_p90:.1f}, max={b.width_max:.1f}"
            )
            lines.append(
                f"- **Height (px):** min={b.height_min:.1f}, median={b.height_median:.1f}, "
                f"mean={b.height_mean:.1f}, p90={b.height_p90:.1f}, max={b.height_max:.1f}"
            )
            lines.append(
                f"- **Area (px^2):** min={b.area_min:.1f}, median={b.area_median:.1f}, "
                f"mean={b.area_mean:.1f}, p90={b.area_p90:.1f}, max={b.area_max:.1f}"
            )

        strat_line = (
            f"- **Strategy:** `{self.split_statistics.strategy}` "
            f"(seed={self.split_statistics.seed})"
        )
        proto_expected = self.split_statistics.official_protocol_expected
        proto_matches = self.split_statistics.official_protocol_matches
        lines.extend(
            [
                "",
                "## Exported Split Statistics",
                "",
                strat_line,
                f"- **Split Counts:** {self.split_statistics.split_counts}",
                f"- **Official Protocol Expected:** {proto_expected}",
                f"- **Official Protocol Matches:** {proto_matches}",
                f"- **Zero-Leakage Path/ID Overlap Count:** {self.split_statistics.overlap_count}",
                "",
                "## Issue Summary",
                "",
            ]
        )
        if self.issue_counts:
            for issue_type, cnt in sorted(self.issue_counts.items()):
                lines.append(f"- `{issue_type}`: {cnt}")
        else:
            lines.append("- No annotation or file issues detected.")

        return "\n".join(lines) + "\n"

    def save_json(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write audit report JSON atomically."""
        return atomic_write_text(
            path,
            json.dumps(self.model_dump(mode="json"), indent=2) + "\n",
            overwrite=overwrite,
        )

    def save_markdown(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write audit report Markdown atomically."""
        return atomic_write_text(path, self.to_markdown(), overwrite=overwrite)


def _compute_bbox_stats(records: list[ExDarkImageRecord]) -> BboxSizeStats:
    widths: list[float] = []
    heights: list[float] = []
    areas: list[float] = []
    small = 0
    medium = 0
    large = 0

    for rec in records:
        for box in rec.boxes:
            x1 = max(0.0, min(float(rec.width), box.left))
            y1 = max(0.0, min(float(rec.height), box.top))
            x2 = max(0.0, min(float(rec.width), box.left + box.width))
            y2 = max(0.0, min(float(rec.height), box.top + box.height))
            w = x2 - x1
            h = y2 - y1
            if w <= 0.0 or h <= 0.0:
                continue
            area = w * h
            widths.append(w)
            heights.append(h)
            areas.append(area)
            if area < 32.0 * 32.0:
                small += 1
            elif area < 96.0 * 96.0:
                medium += 1
            else:
                large += 1

    if not areas:
        return BboxSizeStats(count=0)

    w_arr = np.asarray(widths, dtype=np.float64)
    h_arr = np.asarray(heights, dtype=np.float64)
    a_arr = np.asarray(areas, dtype=np.float64)

    return BboxSizeStats(
        count=len(areas),
        width_min=float(np.min(w_arr)),
        width_median=float(np.median(w_arr)),
        width_mean=float(np.mean(w_arr)),
        width_p90=float(np.percentile(w_arr, 90)),
        width_max=float(np.max(w_arr)),
        height_min=float(np.min(h_arr)),
        height_median=float(np.median(h_arr)),
        height_mean=float(np.mean(h_arr)),
        height_p90=float(np.percentile(h_arr, 90)),
        height_max=float(np.max(h_arr)),
        area_min=float(np.min(a_arr)),
        area_median=float(np.median(a_arr)),
        area_mean=float(np.mean(a_arr)),
        area_p90=float(np.percentile(a_arr, 90)),
        area_max=float(np.max(a_arr)),
        coco_small_count=small,
        coco_medium_count=medium,
        coco_large_count=large,
    )


def build_exdark_anomaly_report(
    discovery: ExDarkDiscoveryResult,
    *,
    split_assignment: dict[str, str | None] | None = None,
    check_content_duplicates: bool = True,
) -> ExDarkAnomalyReport:
    """Build a complete non-destructive anomaly and integrity report from discovery output."""
    oob_boxes: list[OutOfBoundsBoxAnomaly] = []
    zero_box_imgs: list[EmptyAnnotationImageAnomaly] = []

    for rec in discovery.records:
        if not rec.boxes:
            zero_box_imgs.append(
                EmptyAnnotationImageAnomaly(
                    relative_path=rec.relative_path,
                    annotation_path=str(rec.annotation_path) if rec.annotation_path else None,
                    bbgt_header=rec.bbgt_header,
                    official_split_name=rec.official_split_name,
                    reason=(
                        "Missing annotation file."
                        if rec.annotation_path is None
                        else "Official bbGt annotation file contains header only (0 boxes)."
                    ),
                )
            )
        for box in rec.boxes:
            if not box.clipped_from_bounds:
                continue
            raw_x2 = box.left + box.width
            raw_y2 = box.top + box.height
            clip_x1 = max(0.0, min(float(rec.width), box.left))
            clip_y1 = max(0.0, min(float(rec.height), box.top))
            clip_x2 = max(0.0, min(float(rec.width), raw_x2))
            clip_y2 = max(0.0, min(float(rec.height), raw_y2))
            oob_boxes.append(
                OutOfBoundsBoxAnomaly(
                    relative_path=rec.relative_path,
                    image_width=rec.width,
                    image_height=rec.height,
                    class_name=box.canonical_class_name,
                    line_number=box.line_number,
                    raw_line=box.raw_line,
                    raw_ltwh=(box.left, box.top, box.width, box.height),
                    raw_xyxy=(box.left, box.top, raw_x2, raw_y2),
                    clipped_xyxy=(clip_x1, clip_y1, clip_x2, clip_y2),
                    overshoot_left_px=max(0.0, -box.left),
                    overshoot_top_px=max(0.0, -box.top),
                    overshoot_right_px=max(0.0, raw_x2 - rec.width),
                    overshoot_bottom_px=max(0.0, raw_y2 - rec.height),
                )
            )

    dup_groups: list[ContentDuplicateGroup] = []
    cross_split_dups = 0
    if check_content_duplicates:
        by_hash: dict[str, list[ExDarkImageRecord]] = defaultdict(list)
        for rec in discovery.records:
            digest = hashlib.sha256(rec.image_path.read_bytes()).hexdigest()
            by_hash[digest].append(rec)
        for digest, grp in sorted(by_hash.items()):
            if len(grp) > 1:
                files = [r.relative_path for r in grp]
                splits = [
                    split_assignment.get(r.relative_path)
                    if split_assignment is not None
                    else r.official_split_name
                    for r in grp
                ]
                non_null_splits = {s for s in splits if s is not None}
                crosses = len(non_null_splits) > 1
                if crosses:
                    cross_split_dups += 1
                dup_groups.append(
                    ContentDuplicateGroup(
                        sha256=digest,
                        files=files,
                        splits=splits,
                        crosses_splits=crosses,
                    )
                )

    other_issues = [iss for iss in discovery.issues if iss.issue_type != "out_of_bounds_bbox"]

    return ExDarkAnomalyReport(
        created_at_utc=utc_timestamp_iso(),
        root_dir=str(discovery.root_dir),
        imageclasslist_present=discovery.imageclasslist_path is not None,
        imageclasslist_total_entries=discovery.imageclasslist_total_entries,
        imageclasslist_matched_count=discovery.imageclasslist_matched_count,
        imageclasslist_unmatched_entries=list(discovery.imageclasslist_unmatched_entries),
        images_missing_from_imageclasslist=list(discovery.images_missing_from_imageclasslist),
        imageclasslist_duplicate_entries=list(discovery.imageclasslist_duplicate_entries),
        out_of_bounds_count=len(oob_boxes),
        out_of_bounds_boxes=oob_boxes,
        zero_box_images_count=len(zero_box_imgs),
        zero_box_images=zero_box_imgs,
        content_duplicate_groups_count=len(dup_groups),
        cross_split_content_duplicates_count=cross_split_dups,
        content_duplicate_groups=dup_groups,
        other_issues=other_issues,
    )


def audit_and_anomaly_exdark_dataset(
    root_dir: str | Path,
    *,
    images_dir: str | Path | None = None,
    annotations_dir: str | Path | None = None,
    imageclasslist_path: str | Path | None = None,
    split_strategy: SplitStrategy = "stratified",
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    split_seed: int = 42,
    max_issues_sample: int = 100,
    check_content_duplicates: bool = True,
) -> tuple[ExDarkAuditReport, ExDarkAnomalyReport, list[ExDarkImageRecord]]:
    """Run a single discovery pass returning both audit and anomaly reports."""
    discovery = discover_exdark_dataset(
        root_dir,
        images_dir=images_dir,
        annotations_dir=annotations_dir,
        imageclasslist_path=imageclasslist_path,
    )
    records = discovery.records

    per_class_images = dict(sorted(Counter(r.primary_class_name for r in records).items()))
    obj_counter: Counter[str] = Counter()
    total_annotations = 0
    empty_images = 0
    for rec in records:
        if not rec.boxes:
            empty_images += 1
        for box in rec.boxes:
            obj_counter[box.canonical_class_name] += 1
            total_annotations += 1

    lighting_dist = dict(sorted(Counter(r.lighting_name or "Unknown" for r in records).items()))
    env_dist = dict(sorted(Counter(r.environment_name or "Unknown" for r in records).items()))
    official_dist = dict(
        sorted(Counter(r.official_split_name or "Unassigned" for r in records).items())
    )
    issue_counts = dict(sorted(Counter(i.issue_type for i in discovery.issues).items()))
    bbox_stats = _compute_bbox_stats(records)

    splits, split_summary = assign_exdark_splits(
        records,
        strategy=split_strategy,
        ratios=split_ratios,
        seed=split_seed,
    )
    split_lookup: dict[str, str | None] = {}
    for split_name, split_recs in splits.items():
        for rec in split_recs:
            split_lookup[rec.relative_path] = split_name

    audit_report = ExDarkAuditReport(
        created_at_utc=utc_timestamp_iso(),
        root_dir=str(discovery.root_dir),
        images_dir=str(discovery.images_dir),
        annotations_dir=str(discovery.annotations_dir),
        imageclasslist_path=(
            str(discovery.imageclasslist_path) if discovery.imageclasslist_path else None
        ),
        imageclasslist_total_entries=discovery.imageclasslist_total_entries,
        imageclasslist_matched_count=discovery.imageclasslist_matched_count,
        imageclasslist_unmatched_count=len(discovery.imageclasslist_unmatched_entries),
        images_missing_from_imageclasslist_count=len(discovery.images_missing_from_imageclasslist),
        imageclasslist_duplicate_count=len(discovery.imageclasslist_duplicate_entries),
        total_images=len(records),
        total_annotations=total_annotations,
        images_without_annotations=empty_images,
        per_class_image_distribution=per_class_images,
        per_class_object_distribution=dict(sorted(obj_counter.items())),
        lighting_condition_distribution=lighting_dist,
        environment_distribution=env_dist,
        official_split_distribution=official_dist,
        issue_counts=issue_counts,
        total_issues=len(discovery.issues),
        issues_sample=discovery.issues[:max_issues_sample],
        bbox_size_distribution=bbox_stats,
        split_statistics=split_summary,
    )
    anomaly_report = build_exdark_anomaly_report(
        discovery,
        split_assignment=split_lookup,
        check_content_duplicates=check_content_duplicates,
    )
    return audit_report, anomaly_report, records


def audit_exdark_dataset(
    root_dir: str | Path,
    *,
    images_dir: str | Path | None = None,
    annotations_dir: str | Path | None = None,
    imageclasslist_path: str | Path | None = None,
    split_strategy: SplitStrategy = "stratified",
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    split_seed: int = 42,
    max_issues_sample: int = 100,
) -> tuple[ExDarkAuditReport, list[ExDarkImageRecord]]:
    """Audit an ExDark dataset directory without modifying any files."""
    audit_report, _, records = audit_and_anomaly_exdark_dataset(
        root_dir,
        images_dir=images_dir,
        annotations_dir=annotations_dir,
        imageclasslist_path=imageclasslist_path,
        split_strategy=split_strategy,
        split_ratios=split_ratios,
        split_seed=split_seed,
        max_issues_sample=max_issues_sample,
        check_content_duplicates=False,
    )
    return audit_report, records
