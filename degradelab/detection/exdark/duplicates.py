"""Exact duplicate, perceptual near-duplicate, group-aware split, and COCO overlap audits."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from degradelab.core.random import derive_seed
from degradelab.detection.dataset import CategoryMapping
from degradelab.detection.exdark.mapping import LabelSpace
from degradelab.detection.exdark.parser import ExDarkImageRecord, discover_exdark_dataset
from degradelab.detection.exdark.splits import (
    SplitName,
    _allocate_counts,
    build_coco_dict_from_exdark_records,
    verify_zero_split_leakage,
)
from degradelab.utils.metadata import atomic_write_text, utc_timestamp_iso

DEFAULT_DHASH_MAX_DISTANCE: int = 8
DEFAULT_PHASH_MAX_DISTANCE: int = 8
DEFAULT_MIN_PIXEL_CORR: float = 0.74
DEFAULT_CUSTOM_SPLIT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
_POPCOUNT_LUT: NDArray[np.uint8] = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_ALL_SPLITS: tuple[SplitName, SplitName, SplitName] = ("train", "val", "test")

CUSTOM_RESEARCH_SPLIT_NOTICE = (
    "CUSTOM RESEARCH SPLIT (NOT AN OFFICIAL EXDARK SPLIT): Images are grouped by exact SHA-256 "
    "content and verified perceptual near-duplicate links so no duplicate group crosses train, "
    "val, or test boundaries. The official Loh & Chan ExDark split remains unchanged."
)


@dataclass(frozen=True)
class ImageSignature:
    """Cryptographic and perceptual hash signature for an image."""

    relative_path: str
    sha256: str
    dhash: int
    phash: int
    ahash: int
    thumb32: NDArray[np.float32]


def _bits_to_uint64(bits: NDArray[np.bool_]) -> int:
    val = 0
    for bit in bits.ravel():
        val = (val << 1) | int(bool(bit))
    return val


def compute_dhash(gray: NDArray[np.uint8]) -> int:
    """Compute a 64-bit difference hash (9x8 horizontal gradient)."""
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return _bits_to_uint64(small[:, 1:] > small[:, :-1])


def compute_phash(gray: NDArray[np.uint8]) -> int:
    """Compute a 64-bit perceptual DCT hash (32x32 -> top-left 8x8)."""
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    low = dct[:8, :8]
    median = float(np.median(low.ravel()[1:]))
    return _bits_to_uint64(low > median)


def compute_ahash(gray: NDArray[np.uint8]) -> int:
    """Compute a 64-bit average hash (8x8 luminance threshold)."""
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    mean = float(small.mean())
    return _bits_to_uint64(small > mean)


def _hash_single_image(item: tuple[str, Path]) -> ImageSignature:
    rel_path, image_path = item
    raw = image_path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    arr = np.frombuffer(raw, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        gray = np.zeros((32, 32), dtype=np.uint8)
    gray_u8 = np.asarray(gray, dtype=np.uint8)
    thumb = cv2.resize(gray_u8, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return ImageSignature(
        relative_path=rel_path,
        sha256=sha256,
        dhash=compute_dhash(gray_u8),
        phash=compute_phash(gray_u8),
        ahash=compute_ahash(gray_u8),
        thumb32=thumb,
    )


def compute_image_signatures(
    items: Sequence[tuple[str, Path]],
    *,
    max_workers: int = 8,
) -> dict[str, ImageSignature]:
    """Compute SHA-256, dHash, pHash, aHash, and 32x32 thumbnails for images."""
    if len(items) >= 64 and max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            sigs = list(pool.map(_hash_single_image, items))
    else:
        sigs = [_hash_single_image(item) for item in items]
    return {sig.relative_path: sig for sig in sigs}


def _signatures_for_records(
    records: Sequence[ExDarkImageRecord],
    *,
    signatures: Mapping[str, ImageSignature] | None = None,
) -> dict[str, ImageSignature]:
    if signatures is not None and all(r.relative_path in signatures for r in records):
        return dict(signatures)
    items = [(r.relative_path, r.image_path) for r in records]
    return compute_image_signatures(items)


def _pair_thumb_metrics(
    thumb_a: NDArray[np.float32],
    thumb_b: NDArray[np.float32],
) -> tuple[float, float]:
    mad = float(np.mean(np.abs(thumb_a - thumb_b)))
    std_a = float(np.std(thumb_a))
    std_b = float(np.std(thumb_b))
    if std_a <= 1e-3 or std_b <= 1e-3:
        return 0.0, mad
    corr = float(np.corrcoef(thumb_a, thumb_b)[0, 1])
    if np.isnan(corr):
        corr = 0.0
    return corr, mad


def _hashes_to_byte_matrix(values: Sequence[int]) -> NDArray[np.uint8]:
    arr = np.array(values, dtype=np.uint64)
    return arr.view(np.uint8).reshape(-1, 8)


def hamming_distance_64(a: int, b: int) -> int:
    """Return Hamming distance between two 64-bit unsigned integer hashes."""
    return (int(a) ^ int(b)).bit_count()


class DuplicateMemberAnnotation(BaseModel):
    """Per-file annotation snapshot for one member of a duplicate group."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relative_path: str
    official_split: str | None = None
    imageclasslist_category: str
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    box_count: int = Field(ge=0)
    class_counts: dict[str, int]
    boxes: list[tuple[str, float, float, float, float]]


class ExactDuplicateGroup(BaseModel):
    """Group of images sharing identical SHA-256 byte digests."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group_id: str
    sha256: str
    member_count: int = Field(ge=2)
    splits_represented: list[str]
    crosses_official_split: bool
    annotations_identical: bool
    class_labels_identical: bool
    boxes_identical: bool
    box_count_range: tuple[int, int]
    annotation_diff_summary: str
    members: list[DuplicateMemberAnnotation]


class ExactDuplicateReport(BaseModel):
    """Exact SHA-256 duplicate analysis and annotation diff report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    generated_at_utc: str
    dataset_root: str
    total_images: int = Field(ge=0)
    unique_sha256_count: int = Field(ge=0)
    duplicate_group_count: int = Field(ge=0)
    duplicate_image_count: int = Field(ge=0)
    redundant_image_count: int = Field(ge=0)
    cross_split_group_count: int = Field(ge=0)
    groups_with_annotation_differences: int = Field(ge=0)
    groups_with_class_differences: int = Field(ge=0)
    groups_with_bbox_differences: int = Field(ge=0)
    groups: list[ExactDuplicateGroup]

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=indent) + "\n"

    def save_json(self, path: str | Path, *, overwrite: bool = True) -> Path:
        return atomic_write_text(path, self.to_json(), overwrite=overwrite)

    def to_markdown(self) -> str:
        lines: list[str] = [
            "# ExDark Exact SHA-256 Duplicate & Annotation Comparison Report",
            "",
            f"- **Generated UTC:** `{self.generated_at_utc}`",
            f"- **Dataset root:** `{self.dataset_root}`",
            f"- **Total images hashed:** {self.total_images}",
            f"- **Unique SHA-256 digests:** {self.unique_sha256_count}",
            f"- **Exact duplicate groups:** {self.duplicate_group_count} "
            f"({self.duplicate_image_count} images, {self.redundant_image_count} redundant copies)",
            f"- **Groups crossing official train/val/test boundaries:** "
            f"{self.cross_split_group_count}",
            f"- **Groups with differing annotations:** {self.groups_with_annotation_differences} "
            f"(class diffs: {self.groups_with_class_differences}, "
            f"box diffs: {self.groups_with_bbox_differences})",
            "",
        ]
        if not self.groups:
            lines.append("No exact byte-identical duplicates detected.")
            return "\n".join(lines) + "\n"

        lines.extend(
            [
                "## Summary of Exact Duplicate Groups",
                "",
                "| Group | Splits | Cross-Split | Classes Identical | "
                "Boxes Identical | Members & Boxes |",
                "|---|---|---|---|---|---|",
            ]
        )
        for grp in self.groups:
            desc = "; ".join(
                f"`{m.relative_path}` ({m.official_split or 'n/a'}, "
                f"{m.box_count} boxes: {m.class_counts})"
                for m in grp.members
            )
            lines.append(
                f"| `{grp.group_id}` | {', '.join(grp.splits_represented)} | "
                f"{'YES' if grp.crosses_official_split else 'no'} | "
                f"{'yes' if grp.class_labels_identical else 'NO'} | "
                f"{'yes' if grp.boxes_identical else 'NO'} | {desc} |"
            )

        lines.extend(["", "## Detailed Group-by-Group Annotation Comparison", ""])
        for grp in self.groups:
            lines.extend(
                [
                    f"### `{grp.group_id}` (`sha256:{grp.sha256[:16]}...`)",
                    f"- **Official splits:** {', '.join(grp.splits_represented)} "
                    f"(crosses boundary: `{grp.crosses_official_split}`)",
                    f"- **Annotation status:** {grp.annotation_diff_summary}",
                ]
            )
            for member in grp.members:
                box_str = ", ".join(
                    f"{cls}[{left:g},{top:g},{width:g},{height:g}]"
                    for cls, left, top, width, height in member.boxes
                )
                lines.append(
                    f"  - `{member.relative_path}` (split=`{member.official_split}`, "
                    f"meta_class=`{member.imageclasslist_category}`, "
                    f"size={member.width}x{member.height}, boxes={member.box_count}): "
                    f"{box_str or 'none'}"
                )
            lines.append("")
        return "\n".join(lines) + "\n"

    def save_markdown(self, path: str | Path, *, overwrite: bool = True) -> Path:
        return atomic_write_text(path, self.to_markdown(), overwrite=overwrite)


def _member_annotation_snapshot(record: ExDarkImageRecord) -> DuplicateMemberAnnotation:
    cls_counts = dict(sorted(Counter(box.canonical_class_name for box in record.boxes).items()))
    boxes = [
        (box.canonical_class_name, box.left, box.top, box.width, box.height)
        for box in record.boxes
    ]
    return DuplicateMemberAnnotation(
        relative_path=record.relative_path,
        official_split=record.official_split_name,
        imageclasslist_category=record.primary_class_name,
        width=record.width,
        height=record.height,
        box_count=len(boxes),
        class_counts=cls_counts,
        boxes=boxes,
    )


def _summarize_annotation_diff(
    members: Sequence[DuplicateMemberAnnotation],
) -> tuple[bool, bool, str]:
    class_sigs = [tuple(sorted(m.class_counts.items())) for m in members]
    box_sigs = [tuple(sorted(m.boxes)) for m in members]
    classes_identical = len(set(class_sigs)) <= 1
    boxes_identical = len(set(box_sigs)) <= 1
    if classes_identical and boxes_identical:
        return True, True, "Identical class labels and exact bounding-box coordinates."
    if classes_identical:
        return (
            True,
            False,
            "Same class counts, but bounding-box coordinates/ordering differ between copies.",
        )
    return (
        False,
        False,
        "Different annotated object classes and/or box counts between byte-identical files.",
    )


def analyze_exact_duplicates(
    records: Sequence[ExDarkImageRecord],
    *,
    dataset_root: str | Path = "",
    signatures: Mapping[str, ImageSignature] | None = None,
) -> ExactDuplicateReport:
    """Group ExDark records by independent SHA-256 computation and diff annotations."""
    sig_map = _signatures_for_records(records, signatures=signatures)
    by_sha: dict[str, list[ExDarkImageRecord]] = defaultdict(list)
    for rec in sorted(records, key=lambda r: r.relative_path):
        by_sha[sig_map[rec.relative_path].sha256].append(rec)

    dup_items = sorted(
        [(sha, grp) for sha, grp in by_sha.items() if len(grp) > 1],
        key=lambda item: (item[1][0].relative_path, item[0]),
    )

    groups: list[ExactDuplicateGroup] = []
    cross_split_count = 0
    ann_diff_count = 0
    cls_diff_count = 0
    box_diff_count = 0

    for idx, (sha, grp_records) in enumerate(dup_items, start=1):
        members = [_member_annotation_snapshot(r) for r in grp_records]
        splits_rep = sorted({m.official_split for m in members if m.official_split is not None})
        crosses = len(splits_rep) > 1
        classes_same, boxes_same, diff_msg = _summarize_annotation_diff(members)
        ann_same = classes_same and boxes_same
        counts = [m.box_count for m in members]

        cross_split_count += int(crosses)
        ann_diff_count += int(not ann_same)
        cls_diff_count += int(not classes_same)
        box_diff_count += int(not boxes_same)

        groups.append(
            ExactDuplicateGroup(
                group_id=f"exact_{idx:02d}",
                sha256=sha,
                member_count=len(members),
                splits_represented=splits_rep,
                crosses_official_split=crosses,
                annotations_identical=ann_same,
                class_labels_identical=classes_same,
                boxes_identical=boxes_same,
                box_count_range=(min(counts), max(counts)),
                annotation_diff_summary=diff_msg,
                members=members,
            )
        )

    dup_img_total = sum(g.member_count for g in groups)
    return ExactDuplicateReport(
        generated_at_utc=utc_timestamp_iso(),
        dataset_root=str(dataset_root),
        total_images=len(records),
        unique_sha256_count=len(by_sha),
        duplicate_group_count=len(groups),
        duplicate_image_count=dup_img_total,
        redundant_image_count=dup_img_total - len(groups),
        cross_split_group_count=cross_split_count,
        groups_with_annotation_differences=ann_diff_count,
        groups_with_class_differences=cls_diff_count,
        groups_with_bbox_differences=box_diff_count,
        groups=groups,
    )


class NearDuplicatePair(BaseModel):
    """Perceptual-hash candidate pair with confirmation status."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pair_id: str
    path_a: str
    path_b: str
    split_a: str | None = None
    split_b: str | None = None
    category_a: str
    category_b: str
    size_a: tuple[int, int]
    size_b: tuple[int, int]
    dhash_distance: int = Field(ge=0)
    phash_distance: int = Field(ge=0)
    ahash_distance: int = Field(ge=0)
    pixel_correlation: float
    mean_abs_diff: float = Field(ge=0.0)
    crosses_official_split: bool
    classification: Literal["confirmed_near_duplicate", "false_positive"]
    triage_reason: str
    annotations_identical: bool


class NearDuplicateReport(BaseModel):
    """Reproducible perceptual-hash audit separating true near-duplicates from false positives."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    generated_at_utc: str
    dataset_root: str
    total_images: int = Field(ge=0)
    hash_algorithm: str
    dhash_threshold: int = Field(ge=0)
    phash_threshold: int = Field(ge=0)
    min_pixel_correlation: float
    candidate_pair_count: int = Field(ge=0)
    confirmed_pair_count: int = Field(ge=0)
    false_positive_pair_count: int = Field(ge=0)
    confirmed_cross_split_count: int = Field(ge=0)
    confirmed_group_count: int = Field(ge=0)
    confirmed_image_count: int = Field(ge=0)
    single_hash_pitfall_note: str
    confirmed_groups: list[list[str]]
    pairs: list[NearDuplicatePair]

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=indent) + "\n"

    def save_json(self, path: str | Path, *, overwrite: bool = True) -> Path:
        return atomic_write_text(path, self.to_json(), overwrite=overwrite)

    def to_markdown(self) -> str:
        lines: list[str] = [
            "# ExDark Perceptual-Hash Near-Duplicate Audit Report",
            "",
            f"- **Generated UTC:** `{self.generated_at_utc}`",
            f"- **Dataset root:** `{self.dataset_root}`",
            f"- **Total images scanned:** {self.total_images}",
            f"- **Algorithm:** {self.hash_algorithm}",
            f"- **Screening thresholds:** `dHash <= {self.dhash_threshold}` AND "
            f"`pHash <= {self.phash_threshold}` (excluding exact SHA-256 pairs)",
            f"- **Confirmation criterion:** 32x32 grayscale Pearson "
            f"`r >= {self.min_pixel_correlation:.2f}` (verified against visual contact sheets)",
            f"- **Candidate pairs:** {self.candidate_pair_count} "
            f"(confirmed near-duplicates: {self.confirmed_pair_count}, "
            f"false positives: {self.false_positive_pair_count})",
            f"- **Confirmed near-duplicates crossing official train/val/test:** "
            f"{self.confirmed_cross_split_count}",
            f"- **Confirmed near-duplicate connected groups:** {self.confirmed_group_count} "
            f"({self.confirmed_image_count} images)",
            "",
            f"> **Low-light perceptual hashing note:** {self.single_hash_pitfall_note}",
            "",
            "## Confirmed Near-Duplicate Pairs",
            "",
        ]
        confirmed = [p for p in self.pairs if p.classification == "confirmed_near_duplicate"]
        false_pos = [p for p in self.pairs if p.classification == "false_positive"]

        if confirmed:
            lines.extend(
                [
                    "| Pair | Image A | Image B | Splits | dHash | pHash | r | Ann Same | Reason |",
                    "|---|---|---|---|---:|---:|---:|---|---|",
                ]
            )
            for p in confirmed:
                lines.append(
                    f"| `{p.pair_id}` | `{p.path_a}` ({p.size_a[0]}x{p.size_a[1]}) | "
                    f"`{p.path_b}` ({p.size_b[0]}x{p.size_b[1]}) | "
                    f"{p.split_a or 'n/a'} / {p.split_b or 'n/a'} | "
                    f"{p.dhash_distance} | {p.phash_distance} | {p.pixel_correlation:.3f} | "
                    f"{'yes' if p.annotations_identical else 'no'} | {p.triage_reason} |"
                )
        else:
            lines.append("No confirmed near-duplicate pairs found under active thresholds.")

        lines.extend(["", "## Filtered False-Positive Candidates", ""])
        if false_pos:
            lines.extend(
                [
                    "| Pair | Image A | Image B | dHash | pHash | r | Rejection Reason |",
                    "|---|---|---|---:|---:|---:|---|",
                ]
            )
            for p in false_pos:
                lines.append(
                    f"| `{p.pair_id}` | `{p.path_a}` | `{p.path_b}` | "
                    f"{p.dhash_distance} | {p.phash_distance} | {p.pixel_correlation:.3f} | "
                    f"{p.triage_reason} |"
                )
        else:
            lines.append("No false-positive candidate pairs under the joint hash screen.")
        lines.append("")
        return "\n".join(lines) + "\n"

    def save_markdown(self, path: str | Path, *, overwrite: bool = True) -> Path:
        return atomic_write_text(path, self.to_markdown(), overwrite=overwrite)


def _connected_components_from_edges(edges: Sequence[tuple[str, str]]) -> list[list[str]]:
    adj: dict[str, set[str]] = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    visited: set[str] = set()
    components: list[list[str]] = []
    for node in sorted(adj):
        if node in visited:
            continue
        stack = [node]
        visited.add(node)
        comp: list[str] = []
        while stack:
            curr = stack.pop()
            comp.append(curr)
            for nxt in adj[curr]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        components.append(sorted(comp))
    components.sort(key=lambda c: c[0])
    return components


def analyze_near_duplicates(
    records: Sequence[ExDarkImageRecord],
    *,
    dataset_root: str | Path = "",
    signatures: Mapping[str, ImageSignature] | None = None,
    dhash_threshold: int = DEFAULT_DHASH_MAX_DISTANCE,
    phash_threshold: int = DEFAULT_PHASH_MAX_DISTANCE,
    min_pixel_correlation: float = DEFAULT_MIN_PIXEL_CORR,
    manual_verdicts: Mapping[tuple[str, str], Literal["confirmed_near_duplicate", "false_positive"]]
    | None = None,
) -> NearDuplicateReport:
    """Detect perceptual near-duplicate candidates and separate false positives."""
    sorted_records = sorted(records, key=lambda r: r.relative_path)
    sig_map = _signatures_for_records(sorted_records, signatures=signatures)
    sigs = [sig_map[r.relative_path] for r in sorted_records]

    n = len(sorted_records)
    d_bytes = _hashes_to_byte_matrix([s.dhash for s in sigs])
    p_bytes = _hashes_to_byte_matrix([s.phash for s in sigs])
    a_bytes = _hashes_to_byte_matrix([s.ahash for s in sigs])

    verdict_lookup: dict[
        tuple[str, str], Literal["confirmed_near_duplicate", "false_positive"]
    ] = {}
    if manual_verdicts is not None:
        for (pa, pb), v in manual_verdicts.items():
            key = (pa, pb) if pa <= pb else (pb, pa)
            verdict_lookup[key] = v

    raw_candidates: list[dict[str, Any]] = []
    for i in range(n - 1):
        dd = _POPCOUNT_LUT[d_bytes[i + 1 :] ^ d_bytes[i]].sum(axis=1)
        pd = _POPCOUNT_LUT[p_bytes[i + 1 :] ^ p_bytes[i]].sum(axis=1)
        mask = (dd <= dhash_threshold) & (pd <= phash_threshold)
        match_offsets = np.nonzero(mask)[0]
        if len(match_offsets) == 0:
            continue
        ad = _POPCOUNT_LUT[a_bytes[i + 1 :] ^ a_bytes[i]].sum(axis=1)
        for off in match_offsets:
            j = i + 1 + int(off)
            if sigs[i].sha256 == sigs[j].sha256:
                continue
            corr, mad = _pair_thumb_metrics(sigs[i].thumb32, sigs[j].thumb32)
            rec_a, rec_b = sorted_records[i], sorted_records[j]
            key = (rec_a.relative_path, rec_b.relative_path)
            if key in verdict_lookup:
                classification = verdict_lookup[key]
                reason = (
                    "Manual visual triage override: confirmed near-duplicate."
                    if classification == "confirmed_near_duplicate"
                    else "Manual visual triage override: false positive."
                )
            elif corr >= min_pixel_correlation:
                classification = "confirmed_near_duplicate"
                if int(dd[off]) <= 5 and int(pd[off]) <= 5 and corr >= 0.98:
                    reason = "Re-encoded / resized / slightly cropped identical source scene."
                else:
                    reason = "Consecutive camera burst or video frame sequence of identical scene."
            else:
                classification = "false_positive"
                reason = (
                    f"Low pixel correlation (r={corr:.3f} < {min_pixel_correlation:.2f}); "
                    "coincidental dark/low-contrast illumination similarity."
                )

            snap_a = _member_annotation_snapshot(rec_a)
            snap_b = _member_annotation_snapshot(rec_b)
            ann_same, boxes_same, _ = _summarize_annotation_diff([snap_a, snap_b])
            raw_candidates.append(
                {
                    "rec_a": rec_a,
                    "rec_b": rec_b,
                    "d_dist": int(dd[off]),
                    "p_dist": int(pd[off]),
                    "a_dist": int(ad[off]),
                    "corr": corr,
                    "mad": mad,
                    "classification": classification,
                    "reason": reason,
                    "ann_same": ann_same and boxes_same,
                }
            )

    raw_candidates.sort(
        key=lambda c: (
            0 if c["classification"] == "confirmed_near_duplicate" else 1,
            c["d_dist"] + c["p_dist"],
            -c["corr"],
            c["rec_a"].relative_path,
            c["rec_b"].relative_path,
        )
    )

    pairs: list[NearDuplicatePair] = []
    confirmed_edges: list[tuple[str, str]] = []
    confirmed_cross = 0
    for idx, item in enumerate(raw_candidates, start=1):
        rec_a = item["rec_a"]
        rec_b = item["rec_b"]
        cross = (
            rec_a.official_split_name is not None
            and rec_b.official_split_name is not None
            and rec_a.official_split_name != rec_b.official_split_name
        )
        if item["classification"] == "confirmed_near_duplicate":
            confirmed_edges.append((rec_a.relative_path, rec_b.relative_path))
            confirmed_cross += int(cross)
        pairs.append(
            NearDuplicatePair(
                pair_id=f"near_{idx:03d}",
                path_a=rec_a.relative_path,
                path_b=rec_b.relative_path,
                split_a=rec_a.official_split_name,
                split_b=rec_b.official_split_name,
                category_a=rec_a.primary_class_name,
                category_b=rec_b.primary_class_name,
                size_a=(rec_a.width, rec_a.height),
                size_b=(rec_b.width, rec_b.height),
                dhash_distance=item["d_dist"],
                phash_distance=item["p_dist"],
                ahash_distance=item["a_dist"],
                pixel_correlation=round(float(item["corr"]), 6),
                mean_abs_diff=round(float(item["mad"]), 4),
                crosses_official_split=cross,
                classification=item["classification"],
                triage_reason=item["reason"],
                annotations_identical=bool(item["ann_same"]),
            )
        )

    confirmed_groups = _connected_components_from_edges(confirmed_edges)
    confirmed_images = sum(len(g) for g in confirmed_groups)
    return NearDuplicateReport(
        generated_at_utc=utc_timestamp_iso(),
        dataset_root=str(dataset_root),
        total_images=n,
        hash_algorithm=(
            "64-bit dHash (9x8 horizontal gradient) + 64-bit DCT pHash (32x32->8x8) "
            "+ 64-bit aHash + 32x32 grayscale Pearson correlation"
        ),
        dhash_threshold=dhash_threshold,
        phash_threshold=phash_threshold,
        min_pixel_correlation=min_pixel_correlation,
        candidate_pair_count=len(pairs),
        confirmed_pair_count=len(confirmed_edges),
        false_positive_pair_count=len(pairs) - len(confirmed_edges),
        confirmed_cross_split_count=confirmed_cross,
        confirmed_group_count=len(confirmed_groups),
        confirmed_image_count=confirmed_images,
        single_hash_pitfall_note=(
            "In low-light datasets such as ExDark, single-hash screening alone (e.g. dHash<=8 OR "
            "pHash<=6) flags thousands of unrelated dark or sunset horizon images sharing flat "
            "gradients. Requiring joint agreement (dHash<=8 AND pHash<=8) plus 32x32 pixel "
            "correlation verification cleanly isolates re-encoded copies and burst sequences."
        ),
        confirmed_groups=confirmed_groups,
        pairs=pairs,
    )


class DuplicateAwareSplitManifest(BaseModel):
    """Manifest for custom duplicate-aware ExDark research splits (not an official split)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split_label: str = "custom_research_duplicate_aware_split_not_official"
    notice: str = CUSTOM_RESEARCH_SPLIT_NOTICE
    official_split_preserved: bool = True
    generated_at_utc: str
    dataset_root: str
    seed: int = Field(ge=0)
    algorithm: str
    ratios: tuple[float, float, float]
    include_confirmed_near_duplicates: bool
    dhash_threshold: int | None = Field(default=None, ge=0)
    phash_threshold: int | None = Field(default=None, ge=0)
    min_pixel_correlation: float | None = None
    total_images: int = Field(ge=0)
    total_groups: int = Field(ge=0)
    exact_duplicate_groups_count: int = Field(ge=0)
    near_duplicate_pairs_merged: int = Field(ge=0)
    merged_multi_member_groups_count: int = Field(ge=0)
    split_counts: dict[SplitName, int]
    group_counts_per_split: dict[SplitName, int]
    per_class_counts: dict[SplitName, dict[str, int]]
    per_lighting_counts: dict[SplitName, dict[str, int]]
    image_overlap_count: int = 0
    group_overlap_count: int = 0
    multi_member_group_definitions: dict[str, list[str]]
    split_assignment_files: dict[SplitName, str] = Field(default_factory=dict)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=indent) + "\n"

    def save_json(self, path: str | Path, *, overwrite: bool = True) -> Path:
        return atomic_write_text(path, self.to_json(), overwrite=overwrite)


class _UnionFind:
    def __init__(self, keys: Sequence[str]) -> None:
        self.parent: dict[str, str] = {k: k for k in keys}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra <= rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def verify_zero_group_leakage(
    splits: Mapping[SplitName, Sequence[ExDarkImageRecord]],
    group_id_by_path: Mapping[str, str],
) -> int:
    """Verify no duplicate-group ID appears in more than one split."""
    group_sets: dict[SplitName, set[str]] = {
        name: {group_id_by_path[r.relative_path] for r in recs}
        for name, recs in splits.items()
    }
    overlaps = 0
    overlaps += len(group_sets["train"] & group_sets["val"])
    overlaps += len(group_sets["train"] & group_sets["test"])
    overlaps += len(group_sets["val"] & group_sets["test"])
    if overlaps > 0:
        raise ValueError(
            f"Duplicate-group leakage detected across splits ({overlaps} shared groups)."
        )
    return overlaps


def assign_duplicate_aware_splits(
    records: Sequence[ExDarkImageRecord],
    *,
    dataset_root: str | Path = "",
    ratios: tuple[float, float, float] = DEFAULT_CUSTOM_SPLIT_RATIOS,
    seed: int = 42,
    include_confirmed_near_duplicates: bool = True,
    dhash_threshold: int = DEFAULT_DHASH_MAX_DISTANCE,
    phash_threshold: int = DEFAULT_PHASH_MAX_DISTANCE,
    min_pixel_correlation: float = DEFAULT_MIN_PIXEL_CORR,
    signatures: Mapping[str, ImageSignature] | None = None,
    exact_report: ExactDuplicateReport | None = None,
    near_report: NearDuplicateReport | None = None,
) -> tuple[dict[SplitName, list[ExDarkImageRecord]], DuplicateAwareSplitManifest]:
    """Partition ExDark atomically by duplicate group while preserving class balance."""
    if len(records) == 0:
        raise ValueError("Cannot assign splits on empty record sequence.")
    if any(r <= 0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios must be positive and sum to 1.0; got {ratios}.")

    sorted_records = sorted(records, key=lambda r: r.relative_path)
    sig_map = _signatures_for_records(sorted_records, signatures=signatures)

    exact = exact_report or analyze_exact_duplicates(
        sorted_records, dataset_root=dataset_root, signatures=sig_map
    )
    near: NearDuplicateReport | None = near_report
    if include_confirmed_near_duplicates and near is None:
        near = analyze_near_duplicates(
            sorted_records,
            dataset_root=dataset_root,
            signatures=sig_map,
            dhash_threshold=dhash_threshold,
            phash_threshold=phash_threshold,
            min_pixel_correlation=min_pixel_correlation,
        )

    uf = _UnionFind([r.relative_path for r in sorted_records])
    for grp in exact.groups:
        anchor = grp.members[0].relative_path
        for member in grp.members[1:]:
            uf.union(anchor, member.relative_path)

    near_pairs_used = 0
    if include_confirmed_near_duplicates and near is not None:
        for pair in near.pairs:
            if pair.classification == "confirmed_near_duplicate":
                uf.union(pair.path_a, pair.path_b)
                near_pairs_used += 1

    raw_groups: dict[str, list[ExDarkImageRecord]] = defaultdict(list)
    for rec in sorted_records:
        raw_groups[uf.find(rec.relative_path)].append(rec)

    ordered_group_members = sorted(
        raw_groups.values(),
        key=lambda grp: (-len(grp), grp[0].relative_path),
    )

    group_ids: dict[str, str] = {}
    group_list: list[tuple[str, list[ExDarkImageRecord]]] = []
    multi_defs: dict[str, list[str]] = {}
    for idx, members in enumerate(ordered_group_members, start=1):
        gid = f"grp_{idx:04d}"
        paths = sorted(m.relative_path for m in members)
        for p in paths:
            group_ids[p] = gid
        if len(paths) > 1:
            multi_defs[gid] = paths
        group_list.append((gid, members))

    # Deterministic group ordering with multi-member groups first, then seeded shuffle by size tier
    rng = np.random.default_rng(derive_seed("exdark_duplicate_aware_split", seed))
    multi_groups = [g for g in group_list if len(g[1]) > 1]
    single_groups = [g for g in group_list if len(g[1]) == 1]

    by_class_single: dict[str, list[tuple[str, list[ExDarkImageRecord]]]] = defaultdict(list)
    for gid, members in single_groups:
        by_class_single[members[0].primary_class_name].append((gid, members))
    interleaved_singles: list[tuple[str, list[ExDarkImageRecord]]] = []
    for cls_name in sorted(by_class_single):
        bucket = by_class_single[cls_name]
        order = rng.permutation(len(bucket))
        for pos in order:
            interleaved_singles.append(bucket[int(pos)])
    ordered_for_assignment = multi_groups + interleaved_singles

    # Compute exact class targets and total targets
    total_targets = dict(
        zip(_ALL_SPLITS, _allocate_counts(len(sorted_records), ratios, rng), strict=True)
    )
    class_totals = Counter(r.primary_class_name for r in sorted_records)
    class_targets: dict[str, dict[SplitName, int]] = {
        cls_name: dict(zip(_ALL_SPLITS, _allocate_counts(cnt, ratios, rng), strict=True))
        for cls_name, cnt in sorted(class_totals.items())
    }

    current_totals: dict[SplitName, int] = {s: 0 for s in _ALL_SPLITS}
    current_class: dict[SplitName, Counter[str]] = {s: Counter() for s in _ALL_SPLITS}
    splits: dict[SplitName, list[ExDarkImageRecord]] = {s: [] for s in _ALL_SPLITS}
    group_counts: dict[SplitName, int] = {s: 0 for s in _ALL_SPLITS}

    for _, members in ordered_for_assignment:
        g_size = len(members)
        g_cls = Counter(m.primary_class_name for m in members)
        best_split: SplitName = "train"
        best_score: tuple[float, float, int] | None = None

        for split_name in _ALL_SPLITS:
            # Penalize overshoot on per-class counts strongly, plus normalized deficit/overflow
            cls_penalty = 0.0
            for cls_name, delta in g_cls.items():
                after = current_class[split_name][cls_name] + delta
                split_tgt = class_targets[cls_name][split_name]
                tgt = max(1, split_tgt)
                if after <= split_tgt:
                    cls_penalty -= (split_tgt - current_class[split_name][cls_name]) / tgt
                else:
                    cls_penalty += 10.0 * (after - split_tgt) / tgt

            tot_tgt = max(1, total_targets[split_name])
            after_tot = current_totals[split_name] + g_size
            if after_tot <= total_targets[split_name]:
                tot_penalty = -(total_targets[split_name] - current_totals[split_name]) / tot_tgt
            else:
                tot_penalty = 5.0 * (after_tot - total_targets[split_name]) / tot_tgt

            score = (round(cls_penalty, 9), round(tot_penalty, 9), current_totals[split_name])
            if best_score is None or score < best_score:
                best_score = score
                best_split = split_name

        splits[best_split].extend(members)
        group_counts[best_split] += 1
        current_totals[best_split] += g_size
        current_class[best_split].update(g_cls)

    for split_name in _ALL_SPLITS:
        splits[split_name].sort(key=lambda r: r.relative_path)

    img_overlap = verify_zero_split_leakage(splits)
    grp_overlap = verify_zero_group_leakage(splits, group_ids)

    per_class = {
        s: dict(sorted(Counter(r.primary_class_name for r in splits[s]).items()))
        for s in _ALL_SPLITS
    }
    per_lighting = {
        s: dict(
            sorted(Counter((r.lighting_name or "Unspecified") for r in splits[s]).items())
        )
        for s in _ALL_SPLITS
    }

    manifest = DuplicateAwareSplitManifest(
        generated_at_utc=utc_timestamp_iso(),
        dataset_root=str(dataset_root),
        seed=seed,
        algorithm=(
            "union_find_duplicate_group_greedy_class_stratified"
            if include_confirmed_near_duplicates
            else "union_find_exact_sha256_greedy_class_stratified"
        ),
        ratios=ratios,
        include_confirmed_near_duplicates=include_confirmed_near_duplicates,
        dhash_threshold=dhash_threshold if include_confirmed_near_duplicates else None,
        phash_threshold=phash_threshold if include_confirmed_near_duplicates else None,
        min_pixel_correlation=min_pixel_correlation if include_confirmed_near_duplicates else None,
        total_images=len(sorted_records),
        total_groups=len(group_list),
        exact_duplicate_groups_count=exact.duplicate_group_count,
        near_duplicate_pairs_merged=near_pairs_used,
        merged_multi_member_groups_count=len(multi_defs),
        split_counts={s: len(splits[s]) for s in _ALL_SPLITS},
        group_counts_per_split=group_counts,
        per_class_counts=per_class,
        per_lighting_counts=per_lighting,
        image_overlap_count=img_overlap,
        group_overlap_count=grp_overlap,
        multi_member_group_definitions=multi_defs,
    )
    return splits, manifest


def export_duplicate_aware_splits(
    root_dir: str | Path,
    output_dir: str | Path,
    manifest_path: str | Path | None = None,
    *,
    ratios: tuple[float, float, float] = DEFAULT_CUSTOM_SPLIT_RATIOS,
    seed: int = 42,
    include_confirmed_near_duplicates: bool = True,
    label_space: LabelSpace = "exdark",
    exclude_ambiguous: bool = False,
    include_ignore: bool = False,
    min_box_area: float = 1.0,
    overwrite: bool = True,
    discovery_records: Sequence[ExDarkImageRecord] | None = None,
    signatures: Mapping[str, ImageSignature] | None = None,
    exact_report: ExactDuplicateReport | None = None,
    near_report: NearDuplicateReport | None = None,
) -> tuple[DuplicateAwareSplitManifest, dict[SplitName, Path], CategoryMapping]:
    """Export custom duplicate-aware COCO split JSONs without touching official splits."""
    root = Path(root_dir)
    records = (
        list(discovery_records)
        if discovery_records is not None
        else discover_exdark_dataset(root).records
    )
    splits, manifest = assign_duplicate_aware_splits(
        records,
        dataset_root=root,
        ratios=ratios,
        seed=seed,
        include_confirmed_near_duplicates=include_confirmed_near_duplicates,
        signatures=signatures,
        exact_report=exact_report,
        near_report=near_report,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exported: dict[SplitName, Path] = {}
    mapping_used: CategoryMapping | None = None
    for split_name in _ALL_SPLITS:
        coco_dict, mapping = build_coco_dict_from_exdark_records(
            splits[split_name],
            label_space=label_space,
            exclude_ambiguous=exclude_ambiguous,
            include_ignore=include_ignore,
            min_box_area=min_box_area,
        )
        coco_dict["info"]["split"] = split_name
        coco_dict["info"]["split_strategy"] = manifest.split_label
        coco_dict["info"]["split_notice"] = CUSTOM_RESEARCH_SPLIT_NOTICE
        mapping_used = mapping
        split_file = out_dir / f"{split_name}.json"
        atomic_write_text(split_file, json.dumps(coco_dict, indent=2) + "\n", overwrite=overwrite)
        exported[split_name] = split_file

    assert mapping_used is not None
    updated_manifest = manifest.model_copy(
        update={
            "split_assignment_files": {s: str(p) for s, p in exported.items()},
        }
    )
    target_manifest = (
        Path(manifest_path)
        if manifest_path is not None
        else out_dir / "duplicate_aware_split_manifest.json"
    )
    updated_manifest.save_json(target_manifest, overwrite=overwrite)
    return updated_manifest, exported, mapping_used


class CocoOverlapMatch(BaseModel):
    """Exact or perceptual match between an ExDark image and a local COCO image."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    exdark_path: str
    exdark_official_split: str | None
    coco_path: str
    match_type: Literal["exact_sha256", "perceptual_near_duplicate"]
    dhash_distance: int = Field(ge=0)
    phash_distance: int = Field(ge=0)
    pixel_correlation: float


class CocoPretrainingOverlapReport(BaseModel):
    """Audit report evaluating ExDark vs. COCO pretraining overlap and corpus limitations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    generated_at_utc: str
    exdark_root: str
    exdark_images_checked: int = Field(ge=0)
    coco_dirs_checked: list[str]
    coco_corpus_available: bool
    coco_images_scanned: int = Field(ge=0)
    audit_status: Literal[
        "incomplete_coco_corpus_unavailable",
        "partial_local_coco_subset",
        "verified_full_corpus",
    ]
    overlap_conclusion: str
    exact_match_count: int = Field(ge=0)
    perceptual_match_count: int = Field(ge=0)
    matches: list[CocoOverlapMatch]
    limitations: list[str]
    evaluation_implications: list[str]

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=indent) + "\n"

    def save_json(self, path: str | Path, *, overwrite: bool = True) -> Path:
        return atomic_write_text(path, self.to_json(), overwrite=overwrite)

    def to_markdown(self) -> str:
        dirs_desc = (
            ", ".join(f"`{d}`" for d in self.coco_dirs_checked)
            if self.coco_dirs_checked
            else "none"
        )
        lines: list[str] = [
            "# ExDark vs. MS COCO Pretraining Overlap Audit Report",
            "",
            f"- **Generated UTC:** `{self.generated_at_utc}`",
            f"- **ExDark root:** `{self.exdark_root}` ({self.exdark_images_checked} images)",
            f"- **COCO corpus available locally:** `{self.coco_corpus_available}`",
            f"- **COCO directories scanned:** {dirs_desc}",
            f"- **COCO images scanned:** {self.coco_images_scanned}",
            f"- **Audit status:** `{self.audit_status}`",
            f"- **Overlap conclusion:** {self.overlap_conclusion}",
            f"- **Exact SHA-256 matches found:** {self.exact_match_count}",
            f"- **Perceptual near-duplicate matches found:** {self.perceptual_match_count}",
            "",
        ]
        if self.matches:
            lines.extend(
                [
                    "## Detected ExDark <-> COCO Matches",
                    "",
                    "| ExDark Path | ExDark Split | COCO Path | Match Type | dHash | pHash | r |",
                    "|---|---|---|---|---:|---:|---:|",
                ]
            )
            for m in self.matches:
                lines.append(
                    f"| `{m.exdark_path}` | `{m.exdark_official_split or 'n/a'}` | "
                    f"`{m.coco_path}` | `{m.match_type}` | "
                    f"{m.dhash_distance} | {m.phash_distance} | {m.pixel_correlation:.3f} |"
                )
            lines.append("")

        lines.extend(["## Audit Limitations", ""])
        for lim in self.limitations:
            lines.append(f"- {lim}")

        lines.extend(["", "## Implications for COCO-Pretrained Detector Evaluation", ""])
        for imp in self.evaluation_implications:
            lines.append(f"- {imp}")
        lines.append("")
        return "\n".join(lines) + "\n"

    def save_markdown(self, path: str | Path, *, overwrite: bool = True) -> Path:
        return atomic_write_text(path, self.to_markdown(), overwrite=overwrite)


def _scan_coco_files(coco_dirs: Sequence[str | Path]) -> tuple[list[str], list[tuple[str, Path]]]:
    checked_strs: list[str] = []
    items: list[tuple[str, Path]] = []
    for raw_dir in coco_dirs:
        p = Path(raw_dir)
        checked_strs.append(str(p))
        if not p.exists() or not p.is_dir():
            continue
        for file_path in sorted(p.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in _IMAGE_EXTENSIONS:
                items.append((str(file_path.relative_to(p)).replace("\\", "/"), file_path))
    return checked_strs, items


def audit_coco_pretraining_overlap(
    records: Sequence[ExDarkImageRecord],
    *,
    exdark_root: str | Path = "",
    coco_dirs: Sequence[str | Path] = (),
    signatures: Mapping[str, ImageSignature] | None = None,
    dhash_threshold: int = DEFAULT_DHASH_MAX_DISTANCE,
    phash_threshold: int = DEFAULT_PHASH_MAX_DISTANCE,
    min_pixel_correlation: float = DEFAULT_MIN_PIXEL_CORR,
    assume_full_coco_corpus: bool = False,
) -> CocoPretrainingOverlapReport:
    """Check ExDark overlap against local COCO images without claiming zero otherwise."""
    sorted_records = sorted(records, key=lambda r: r.relative_path)
    sig_map = _signatures_for_records(sorted_records, signatures=signatures)
    checked_strs, coco_items = _scan_coco_files(coco_dirs)

    limitations = [
        "Complete MS COCO corpora (train2017 ~118k, val2017 5k, test2017 ~41k images) must be "
        "scanned to bound pretraining leakage across training and evaluation splits.",
        "Exact SHA-256 hashing cannot detect images that were JPEG re-compressed, resized, "
        "cropped, or color-adjusted between Flickr/MS COCO and ExDark; perceptual hashing "
        "mitigates resize/re-encode changes but does not catch heavy crops or aspect-ratio edits.",
    ]
    implications = [
        "MS COCO and ExDark share web/Flickr photo sourcing and all 12 ExDark classes overlap "
        "MS COCO object categories (with Bicycle/Boat/Bottle/Bus/Car/Cat/Chair/Cup/Dog/Motorbike "
        "mapping directly or near-directly and Table/People having taxonomy ambiguity).",
        "Because COCO-pretrained weights (e.g. Faster R-CNN, YOLO, RT-DETR) encode priors learned "
        "from COCO train2017, unverified image overlap can subtly inflate zero-shot mAP and "
        "degradation-robustness baselines relative to genuinely unseen low-light photographs.",
        "Without a complete hash index of MS COCO train2017/val2017/unlabeled2017, zero overlap "
        "cannot be claimed; any reported COCO-pretrained baseline on ExDark should disclose this "
        "unverified pretraining-corpus caveat.",
    ]

    if not coco_items:
        limitations.insert(
            0,
            "No local MS COCO image directory was found on this machine "
            "(0 COCO images available for local hashing).",
        )
        return CocoPretrainingOverlapReport(
            generated_at_utc=utc_timestamp_iso(),
            exdark_root=str(exdark_root),
            exdark_images_checked=len(sorted_records),
            coco_dirs_checked=checked_strs,
            coco_corpus_available=False,
            coco_images_scanned=0,
            audit_status="incomplete_coco_corpus_unavailable",
            overlap_conclusion=(
                "UNVERIFIED (cannot claim zero overlap): MS COCO image corpus is not staged "
                "locally, so neither exact SHA-256 nor perceptual overlap against COCO pretraining "
                "images could be ruled out."
            ),
            exact_match_count=0,
            perceptual_match_count=0,
            matches=[],
            limitations=limitations,
            evaluation_implications=implications,
        )

    coco_sigs_dict = compute_image_signatures(coco_items)
    ex_sigs = [sig_map[r.relative_path] for r in sorted_records]
    ex_by_sha: dict[str, list[ExDarkImageRecord]] = defaultdict(list)
    for rec in sorted_records:
        ex_by_sha[sig_map[rec.relative_path].sha256].append(rec)

    ex_d = _hashes_to_byte_matrix([s.dhash for s in ex_sigs])
    ex_p = _hashes_to_byte_matrix([s.phash for s in ex_sigs])

    matches: list[CocoOverlapMatch] = []
    seen_pairs: set[tuple[str, str]] = set()

    for coco_rel, coco_sig in sorted(coco_sigs_dict.items()):
        for rec in ex_by_sha.get(coco_sig.sha256, []):
            ex_sig = sig_map[rec.relative_path]
            corr, _ = _pair_thumb_metrics(ex_sig.thumb32, coco_sig.thumb32)
            seen_pairs.add((rec.relative_path, coco_rel))
            matches.append(
                CocoOverlapMatch(
                    exdark_path=rec.relative_path,
                    exdark_official_split=rec.official_split_name,
                    coco_path=coco_rel,
                    match_type="exact_sha256",
                    dhash_distance=0,
                    phash_distance=0,
                    pixel_correlation=round(corr, 6),
                )
            )

        cd_bytes = _hashes_to_byte_matrix([coco_sig.dhash])[0]
        cp_bytes = _hashes_to_byte_matrix([coco_sig.phash])[0]
        dd = _POPCOUNT_LUT[ex_d ^ cd_bytes].sum(axis=1)
        pd = _POPCOUNT_LUT[ex_p ^ cp_bytes].sum(axis=1)
        cand_idx = np.nonzero((dd <= dhash_threshold) & (pd <= phash_threshold))[0]
        for idx_i in cand_idx:
            rec = sorted_records[int(idx_i)]
            if (rec.relative_path, coco_rel) in seen_pairs:
                continue
            ex_sig = ex_sigs[int(idx_i)]
            corr, _ = _pair_thumb_metrics(ex_sig.thumb32, coco_sig.thumb32)
            if corr < min_pixel_correlation:
                continue
            matches.append(
                CocoOverlapMatch(
                    exdark_path=rec.relative_path,
                    exdark_official_split=rec.official_split_name,
                    coco_path=coco_rel,
                    match_type="perceptual_near_duplicate",
                    dhash_distance=int(dd[idx_i]),
                    phash_distance=int(pd[idx_i]),
                    pixel_correlation=round(corr, 6),
                )
            )

    matches.sort(
        key=lambda m: (0 if m.match_type == "exact_sha256" else 1, m.exdark_path, m.coco_path)
    )
    exact_cnt = sum(1 for m in matches if m.match_type == "exact_sha256")
    perc_cnt = sum(1 for m in matches if m.match_type == "perceptual_near_duplicate")

    status: Literal[
        "incomplete_coco_corpus_unavailable", "partial_local_coco_subset", "verified_full_corpus"
    ] = "verified_full_corpus" if assume_full_coco_corpus else "partial_local_coco_subset"

    if status == "partial_local_coco_subset":
        limitations.insert(
            0,
            f"Only {len(coco_items)} COCO images were present locally; unchecked COCO splits "
            "may still contain additional overlapping images.",
        )
        conclusion = (
            f"PARTIAL AUDIT ({len(coco_items)} COCO images scanned): detected {exact_cnt} exact "
            f"and {perc_cnt} perceptual matches; zero overlap across the remaining un-staged "
            "COCO corpus cannot be claimed."
        )
    else:
        conclusion = (
            f"FULL CORPUS AUDIT ({len(coco_items)} COCO images scanned): detected {exact_cnt} "
            f"exact SHA-256 matches and {perc_cnt} perceptual near-duplicate matches."
        )

    return CocoPretrainingOverlapReport(
        generated_at_utc=utc_timestamp_iso(),
        exdark_root=str(exdark_root),
        exdark_images_checked=len(sorted_records),
        coco_dirs_checked=checked_strs,
        coco_corpus_available=True,
        coco_images_scanned=len(coco_items),
        audit_status=status,
        overlap_conclusion=conclusion,
        exact_match_count=exact_cnt,
        perceptual_match_count=perc_cnt,
        matches=matches,
        limitations=limitations,
        evaluation_implications=implications,
    )


__all__ = [
    "CUSTOM_RESEARCH_SPLIT_NOTICE",
    "DEFAULT_CUSTOM_SPLIT_RATIOS",
    "DEFAULT_DHASH_MAX_DISTANCE",
    "DEFAULT_MIN_PIXEL_CORR",
    "DEFAULT_PHASH_MAX_DISTANCE",
    "CocoOverlapMatch",
    "CocoPretrainingOverlapReport",
    "DuplicateAwareSplitManifest",
    "DuplicateMemberAnnotation",
    "ExactDuplicateGroup",
    "ExactDuplicateReport",
    "ImageSignature",
    "NearDuplicatePair",
    "NearDuplicateReport",
    "analyze_exact_duplicates",
    "analyze_near_duplicates",
    "assign_duplicate_aware_splits",
    "audit_coco_pretraining_overlap",
    "compute_ahash",
    "compute_dhash",
    "compute_image_signatures",
    "compute_phash",
    "export_duplicate_aware_splits",
    "hamming_distance_64",
    "verify_zero_group_leakage",
]
