"""Reproducible train/val/test splitting and non-destructive COCO JSON export for ExDark."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from degradelab.core.base import EvaluationError
from degradelab.core.random import derive_seed
from degradelab.detection.dataset import CategoryMapping
from degradelab.detection.exdark.constants import EXDARK_TO_COCO_BY_EXDARK_ID
from degradelab.detection.exdark.mapping import LabelSpace, build_exdark_category_mapping
from degradelab.detection.exdark.parser import ExDarkImageRecord
from degradelab.utils.metadata import atomic_write_text, utc_timestamp_iso

SplitName = Literal["train", "val", "test"]
SplitStrategy = Literal["official", "stratified"]


OFFICIAL_PROTOCOL_COUNTS: dict[SplitName, int] = {
    "train": 3000,
    "val": 1800,
    "test": 2563,
}


class ExDarkSplitSummary(BaseModel):
    """Summary statistics and leakage verification for ExDark train/val/test splits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    strategy: SplitStrategy
    seed: int | None = Field(default=None, ge=0)
    ratios: tuple[float, float, float] | None
    split_counts: dict[SplitName, int]
    per_class_counts: dict[SplitName, dict[str, int]]
    per_lighting_counts: dict[SplitName, dict[str, int]]
    leakage_checked: bool = True
    overlap_count: int = 0
    official_protocol_expected: dict[SplitName, int] | None = None
    official_protocol_matches: bool | None = None


def _allocate_counts(
    total: int,
    ratios: tuple[float, float, float],
    rng: np.random.Generator,
) -> tuple[int, int, int]:
    """Allocate integer counts for ``(train, val, test)`` preserving sum == ``total``."""
    if total == 0:
        return 0, 0, 0
    if total == 1:
        chosen = int(rng.choice(3, p=ratios))
        counts = [0, 0, 0]
        counts[chosen] = 1
        return counts[0], counts[1], counts[2]

    raw = [total * r for r in ratios]
    floors = [int(x) for x in raw]
    remainder = total - sum(floors)
    tie_breakers = [float(rng.random()) for _ in range(3)]
    order = sorted(
        range(3),
        key=lambda idx: (round(raw[idx] - floors[idx], 9), tie_breakers[idx]),
        reverse=True,
    )
    for idx in order[:remainder]:
        floors[idx] += 1

    # Ensure train receives at least 1 sample when total >= 2 and train ratio > 0
    if floors[0] == 0 and ratios[0] > 0.0:
        max_idx = 1 if floors[1] >= floors[2] else 2
        floors[max_idx] -= 1
        floors[0] += 1
    return floors[0], floors[1], floors[2]


def verify_zero_split_leakage(splits: dict[SplitName, list[ExDarkImageRecord]]) -> int:
    """Verify no ``image_id``, ``relative_path``, or resolved ``image_path`` crosses splits."""
    seen_ids: dict[int, SplitName] = {}
    seen_rel: dict[str, SplitName] = {}
    seen_paths: dict[Path, SplitName] = {}
    overlaps = 0

    for split_name, records in splits.items():
        for rec in records:
            if rec.image_id in seen_ids and seen_ids[rec.image_id] != split_name:
                overlaps += 1
            seen_ids[rec.image_id] = split_name

            if rec.relative_path in seen_rel and seen_rel[rec.relative_path] != split_name:
                overlaps += 1
            seen_rel[rec.relative_path] = split_name

            resolved = rec.image_path.resolve()
            if resolved in seen_paths and seen_paths[resolved] != split_name:
                overlaps += 1
            seen_paths[resolved] = split_name

    if overlaps > 0:
        raise EvaluationError(f"Detected {overlaps} leaked sample(s) across ExDark splits.")
    return overlaps


def assign_exdark_splits(
    records: list[ExDarkImageRecord],
    *,
    strategy: SplitStrategy = "stratified",
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> tuple[dict[SplitName, list[ExDarkImageRecord]], ExDarkSplitSummary]:
    """Partition ExDark records reproducibly into ``train``, ``val``, and ``test`` splits."""
    if not records:
        raise EvaluationError("Cannot split an empty ExDark record list.")
    if any(r < 0.0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise EvaluationError(f"Split ratios must be non-negative and sum to 1.0, got {ratios}.")

    splits: dict[SplitName, list[ExDarkImageRecord]] = {"train": [], "val": [], "test": []}

    if strategy == "official":
        missing_split = [r.relative_path for r in records if r.official_split_name is None]
        if missing_split:
            raise EvaluationError(
                f"Official split requested, but {len(missing_split)} image(s) lack "
                f"imageclasslist.txt split labels (e.g. '{missing_split[0]}')."
            )
        for rec in sorted(records, key=lambda r: r.relative_path):
            assert rec.official_split_name is not None
            splits[rec.official_split_name].append(rec)
    elif strategy == "stratified":
        raw_strata: dict[tuple[str, str], list[ExDarkImageRecord]] = defaultdict(list)
        for rec in records:
            light_key = rec.lighting_name or "Unknown"
            raw_strata[(rec.primary_class_name, light_key)].append(rec)

        # Merge rare (class, lighting) strata (< 3 images) per class so small cells
        # still distribute proportionally across train/val/test without train bias.
        merged_strata: dict[tuple[str, str], list[ExDarkImageRecord]] = defaultdict(list)
        for (cls_name, light_key), items in raw_strata.items():
            target_key = (
                (cls_name, light_key) if len(items) >= 3 else (cls_name, "__rare_lighting__")
            )
            merged_strata[target_key].extend(items)

        for stratum_key in sorted(merged_strata.keys()):
            group = sorted(merged_strata[stratum_key], key=lambda r: r.relative_path)
            stratum_seed = derive_seed(seed, "exdark_split", stratum_key[0], stratum_key[1])
            rng = np.random.Generator(np.random.PCG64(stratum_seed))
            perm = rng.permutation(len(group))
            shuffled = [group[int(i)] for i in perm]

            n_train, n_val, _ = _allocate_counts(len(shuffled), ratios, rng)
            splits["train"].extend(shuffled[:n_train])
            splits["val"].extend(shuffled[n_train : n_train + n_val])
            splits["test"].extend(shuffled[n_train + n_val :])

        for split_name in splits:
            splits[split_name].sort(key=lambda r: r.image_id)
    else:
        raise EvaluationError(f"Unsupported ExDark split strategy: {strategy!r}.")

    overlap_count = verify_zero_split_leakage(splits)
    per_class: dict[SplitName, dict[str, int]] = {}
    per_lighting: dict[SplitName, dict[str, int]] = {}
    for split_name, items in splits.items():
        per_class[split_name] = dict(sorted(Counter(r.primary_class_name for r in items).items()))
        per_lighting[split_name] = dict(
            sorted(Counter(r.lighting_name or "Unknown" for r in items).items())
        )

    split_counts = {k: len(v) for k, v in splits.items()}
    is_official = strategy == "official"
    protocol_expected = dict(OFFICIAL_PROTOCOL_COUNTS) if is_official else None
    protocol_matches = (split_counts == OFFICIAL_PROTOCOL_COUNTS) if is_official else None

    summary = ExDarkSplitSummary(
        strategy=strategy,
        seed=None if is_official else seed,
        ratios=None if is_official else ratios,
        split_counts=split_counts,
        per_class_counts=per_class,
        per_lighting_counts=per_lighting,
        leakage_checked=True,
        overlap_count=overlap_count,
        official_protocol_expected=protocol_expected,
        official_protocol_matches=protocol_matches,
    )
    return splits, summary


def build_coco_dict_from_exdark_records(
    records: list[ExDarkImageRecord],
    *,
    label_space: LabelSpace = "exdark",
    exclude_ambiguous: bool = False,
    include_ignore: bool = False,
    min_box_area: float = 1.0,
) -> tuple[dict[str, Any], CategoryMapping]:
    """Convert parsed ExDark records into an in-memory COCO-format dictionary."""
    category_mapping = build_exdark_category_mapping(
        label_space=label_space,
        exclude_ambiguous=exclude_ambiguous,
    )

    images_meta: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1

    for rec in sorted(records, key=lambda r: r.image_id):
        images_meta.append(
            {
                "id": rec.image_id,
                "file_name": rec.relative_path,
                "width": rec.width,
                "height": rec.height,
                "exdark_meta": {
                    "primary_class_id": rec.primary_class_id,
                    "primary_class_name": rec.primary_class_name,
                    "lighting_id": rec.lighting_id,
                    "lighting_name": rec.lighting_name,
                    "environment_id": rec.environment_id,
                    "environment_name": rec.environment_name,
                    "official_split_name": rec.official_split_name,
                },
            }
        )

        for box in rec.boxes:
            if not include_ignore and box.ignore != 0:
                continue
            spec = EXDARK_TO_COCO_BY_EXDARK_ID[box.exdark_class_id]
            if exclude_ambiguous and spec.is_ambiguous:
                continue

            x1 = max(0.0, min(float(rec.width), box.left))
            y1 = max(0.0, min(float(rec.height), box.top))
            x2 = max(0.0, min(float(rec.width), box.left + box.width))
            y2 = max(0.0, min(float(rec.height), box.top + box.height))
            w = x2 - x1
            h = y2 - y1
            area = w * h
            if w <= 0.0 or h <= 0.0 or area < float(min_box_area):
                continue

            target_cat_id = spec.coco_id if label_space == "coco" else spec.exdark_id
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": rec.image_id,
                    "category_id": target_cat_id,
                    "bbox": [x1, y1, w, h],
                    "area": area,
                    "iscrowd": 0,
                    "exdark_raw": {
                        "class_name": box.raw_class_name,
                        "exdark_class_id": box.exdark_class_id,
                        "raw_bbox_ltwh": [box.left, box.top, box.width, box.height],
                        "occlusion": box.occlusion,
                        "ignore": box.ignore,
                        "angle": box.angle,
                    },
                }
            )
            ann_id += 1

    coco_payload: dict[str, Any] = {
        "info": {
            "description": f"ExDark non-destructive COCO view (label_space={label_space})",
            "created_at_utc": utc_timestamp_iso(),
        },
        "licenses": [],
        "images": images_meta,
        "annotations": annotations,
        "categories": category_mapping.coco_categories,
    }
    return coco_payload, category_mapping


def export_exdark_coco_splits(
    records: list[ExDarkImageRecord],
    output_dir: str | Path,
    *,
    strategy: SplitStrategy = "stratified",
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    label_space: LabelSpace = "exdark",
    exclude_ambiguous: bool = False,
    include_ignore: bool = False,
    overwrite: bool = False,
) -> tuple[dict[SplitName, Path], ExDarkSplitSummary]:
    """Export non-destructive COCO JSON split files and ``split_manifest.json``."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    splits, summary = assign_exdark_splits(
        records,
        strategy=strategy,
        ratios=ratios,
        seed=seed,
    )

    exported: dict[SplitName, Path] = {}
    for split_name, split_records in splits.items():
        coco_dict, _ = build_coco_dict_from_exdark_records(
            split_records,
            label_space=label_space,
            exclude_ambiguous=exclude_ambiguous,
            include_ignore=include_ignore,
        )
        out_file = out_root / f"{split_name}.json"
        atomic_write_text(out_file, json.dumps(coco_dict, indent=2) + "\n", overwrite=overwrite)
        exported[split_name] = out_file

    manifest_payload = {
        "created_at_utc": utc_timestamp_iso(),
        "split_method": strategy,
        "seed": summary.seed,
        "label_space": label_space,
        "exclude_ambiguous": exclude_ambiguous,
        "official_protocol_expected": summary.official_protocol_expected,
        "official_protocol_matches": summary.official_protocol_matches,
        "zero_leakage_verified": summary.leakage_checked and summary.overlap_count == 0,
        "split_summary": summary.model_dump(mode="json"),
        "files": {k: str(v) for k, v in exported.items()},
    }
    atomic_write_text(
        out_root / "split_manifest.json",
        json.dumps(manifest_payload, indent=2) + "\n",
        overwrite=overwrite,
    )
    return exported, summary
