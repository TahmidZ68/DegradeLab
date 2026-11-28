"""Non-destructive parser for official ExDark ``bbGt`` annotations and ``imageclasslist.txt``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from degradelab.core.base import EvaluationError
from degradelab.detection.exdark.constants import (
    EXDARK_CLASS_ID_TO_NAME,
    EXDARK_CLASS_NAME_LOWER_TO_CANONICAL,
    EXDARK_CLASS_NAME_TO_ID,
    EXDARK_ENVIRONMENTS,
    EXDARK_LIGHTING_CONDITIONS,
    EXDARK_OFFICIAL_SPLITS,
)
from degradelab.utils.io import SUPPORTED_IMAGE_EXTENSIONS

IssueType = Literal[
    "missing_annotation_file",
    "missing_image_file",
    "unreadable_image",
    "malformed_bbgt_line",
    "unknown_class",
    "non_positive_bbox",
    "out_of_bounds_bbox",
    "malformed_imageclasslist_line",
    "duplicate_imageclasslist_entry",
    "unmatched_imageclasslist_entry",
    "missing_imageclasslist_entry",
    "missing_metadata_column",
    "imageclasslist_mismatch",
]


class ExDarkRawBox(BaseModel):
    """Single parsed bounding box preserving all original ExDark ``bbGt`` attributes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    raw_class_name: str
    canonical_class_name: str
    exdark_class_id: int
    left: float
    top: float
    width: float
    height: float
    occlusion: float = 0.0
    ignore: int = 0
    angle: float = 0.0
    extra_coords: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    line_number: int = Field(ge=1)
    raw_line: str
    clipped_from_bounds: bool = False


class ExDarkAnnotationIssue(BaseModel):
    """Structured record of missing, malformed, or out-of-bounds ExDark annotations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    issue_type: IssueType
    relative_path: str
    file_path: str | None = None
    line_number: int | None = None
    detail: str


class ExDarkImageRecord(BaseModel):
    """Complete parsed metadata and raw bounding boxes for one ExDark image."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image_id: int = Field(ge=1)
    file_name: str
    relative_path: str
    image_path: Path
    annotation_path: Path | None = None
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    primary_class_id: int = Field(ge=1, le=12)
    primary_class_name: str
    lighting_id: int | None = Field(default=None, ge=1, le=10)
    lighting_name: str | None = None
    environment_id: int | None = Field(default=None, ge=1, le=2)
    environment_name: str | None = None
    official_split_id: int | None = Field(default=None, ge=1, le=3)
    official_split_name: Literal["train", "val", "test"] | None = None
    bbgt_header: str | None = None
    boxes: list[ExDarkRawBox] = Field(default_factory=list)


@dataclass(frozen=True)
class ImageClassListEntry:
    """Single row parsed from ExDark ``imageclasslist.txt``."""

    name: str
    class_id: int
    lighting_id: int | None
    environment_id: int | None
    split_id: int | None


@dataclass(frozen=True)
class ExDarkDiscoveryResult:
    """Complete non-destructive discovery and parse output for an ExDark directory."""

    root_dir: Path
    images_dir: Path
    annotations_dir: Path
    imageclasslist_path: Path | None
    records: list[ExDarkImageRecord]
    issues: list[ExDarkAnnotationIssue]
    imageclasslist_total_entries: int = 0
    imageclasslist_matched_count: int = 0
    imageclasslist_unmatched_entries: tuple[str, ...] = ()
    images_missing_from_imageclasslist: tuple[str, ...] = ()
    imageclasslist_duplicate_entries: tuple[str, ...] = ()


def _normalize_class_name(raw_name: str) -> str | None:
    cleaned = raw_name.strip().lower()
    if cleaned in EXDARK_CLASS_NAME_LOWER_TO_CANONICAL:
        return EXDARK_CLASS_NAME_LOWER_TO_CANONICAL[cleaned]
    return None


def parse_imageclasslist(
    path: str | Path,
) -> tuple[dict[str, ImageClassListEntry], list[ExDarkAnnotationIssue]]:
    """Parse ExDark ``imageclasslist.txt`` into a lookup keyed by filename/relative key."""
    list_path = Path(path)
    if not list_path.exists():
        raise EvaluationError(f"ExDark imageclasslist.txt not found: {list_path}")

    entries: dict[str, ImageClassListEntry] = {}
    issues: list[ExDarkAnnotationIssue] = []
    seen_exact: set[str] = set()

    for line_no, raw_line in enumerate(list_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("%") or stripped.startswith("#"):
            continue
        parts = stripped.split()
        # Skip header line e.g. "Name | Class | Light | In/Out | Train/Val/Test"
        if line_no == 1 and parts[0].lower() in {"name", "image", "filename"}:
            continue
        if len(parts) < 2:
            issues.append(
                ExDarkAnnotationIssue(
                    issue_type="malformed_imageclasslist_line",
                    relative_path=list_path.name,
                    file_path=str(list_path),
                    line_number=line_no,
                    detail=f"Expected >=2 columns in imageclasslist.txt, got: {raw_line!r}",
                )
            )
            continue

        img_name = parts[0].replace("\\", "/")
        if img_name in seen_exact:
            issues.append(
                ExDarkAnnotationIssue(
                    issue_type="duplicate_imageclasslist_entry",
                    relative_path=img_name,
                    file_path=str(list_path),
                    line_number=line_no,
                    detail=f"Duplicate entry '{img_name}' in imageclasslist.txt.",
                )
            )
        seen_exact.add(img_name)

        try:
            class_id = int(parts[1])
            lighting_id = int(parts[2]) if len(parts) >= 3 else None
            env_id = int(parts[3]) if len(parts) >= 4 else None
            split_id = int(parts[4]) if len(parts) >= 5 else None
        except ValueError:
            issues.append(
                ExDarkAnnotationIssue(
                    issue_type="malformed_imageclasslist_line",
                    relative_path=img_name,
                    file_path=str(list_path),
                    line_number=line_no,
                    detail=f"Non-integer metadata column in imageclasslist.txt: {raw_line!r}",
                )
            )
            continue

        if class_id not in EXDARK_CLASS_ID_TO_NAME:
            issues.append(
                ExDarkAnnotationIssue(
                    issue_type="malformed_imageclasslist_line",
                    relative_path=img_name,
                    file_path=str(list_path),
                    line_number=line_no,
                    detail=f"Unknown ExDark class_id={class_id} in imageclasslist.txt.",
                )
            )
            continue

        valid_light = lighting_id if lighting_id in EXDARK_LIGHTING_CONDITIONS else None
        valid_env = env_id if env_id in EXDARK_ENVIRONMENTS else None
        valid_split = split_id if split_id in EXDARK_OFFICIAL_SPLITS else None
        if valid_light is None or valid_env is None or valid_split is None:
            issues.append(
                ExDarkAnnotationIssue(
                    issue_type="missing_metadata_column",
                    relative_path=img_name,
                    file_path=str(list_path),
                    line_number=line_no,
                    detail=(
                        f"Missing or invalid metadata column(s) for '{img_name}': "
                        f"light={lighting_id}, env={env_id}, split={split_id}."
                    ),
                )
            )

        entry = ImageClassListEntry(
            name=img_name,
            class_id=class_id,
            lighting_id=valid_light,
            environment_id=valid_env,
            split_id=valid_split,
        )
        entries[img_name] = entry
        entries.setdefault(Path(img_name).name, entry)

    return entries, issues


def parse_bbgt_file(
    txt_path: str | Path,
    *,
    image_width: int,
    image_height: int,
    relative_path: str,
) -> tuple[str | None, list[ExDarkRawBox], list[ExDarkAnnotationIssue]]:
    """Parse one ExDark ``bbGt version=3`` annotation text file."""
    ann_path = Path(txt_path)
    lines = ann_path.read_text(encoding="utf-8", errors="replace").splitlines()
    header: str | None = None
    parsed_boxes: list[ExDarkRawBox] = []
    issues: list[ExDarkAnnotationIssue] = []

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("%"):
            if header is None:
                header = stripped
            continue

        tokens = stripped.split()
        if len(tokens) < 5:
            issues.append(
                ExDarkAnnotationIssue(
                    issue_type="malformed_bbgt_line",
                    relative_path=relative_path,
                    file_path=str(ann_path),
                    line_number=line_no,
                    detail=f"Expected >=5 tokens ('class l t w h ...'), got: {raw_line!r}",
                )
            )
            continue

        raw_cls = tokens[0]
        canonical_cls = _normalize_class_name(raw_cls)
        if canonical_cls is None:
            issues.append(
                ExDarkAnnotationIssue(
                    issue_type="unknown_class",
                    relative_path=relative_path,
                    file_path=str(ann_path),
                    line_number=line_no,
                    detail=f"Unknown ExDark object class '{raw_cls}' in {ann_path.name}.",
                )
            )
            continue

        try:
            left = float(tokens[1])
            top = float(tokens[2])
            width = float(tokens[3])
            height = float(tokens[4])
            occlusion = float(tokens[5]) if len(tokens) > 5 else 0.0
            ignore = int(float(tokens[6])) if len(tokens) > 6 else 0
            angle = float(tokens[7]) if len(tokens) > 7 else 0.0
            extra_vals = tuple(
                float(tokens[i]) if len(tokens) > i else 0.0 for i in (8, 9, 10, 11)
            )
        except ValueError:
            issues.append(
                ExDarkAnnotationIssue(
                    issue_type="malformed_bbgt_line",
                    relative_path=relative_path,
                    file_path=str(ann_path),
                    line_number=line_no,
                    detail=f"Non-numeric coordinate in bbGt line: {raw_line!r}",
                )
            )
            continue

        if width <= 0.0 or height <= 0.0:
            issues.append(
                ExDarkAnnotationIssue(
                    issue_type="non_positive_bbox",
                    relative_path=relative_path,
                    file_path=str(ann_path),
                    line_number=line_no,
                    detail=f"Non-positive box size (w={width}, h={height}) in {ann_path.name}.",
                )
            )
            continue

        x2 = left + width
        y2 = top + height
        out_of_bounds = left < 0.0 or top < 0.0 or x2 > image_width or y2 > image_height
        if out_of_bounds:
            issues.append(
                ExDarkAnnotationIssue(
                    issue_type="out_of_bounds_bbox",
                    relative_path=relative_path,
                    file_path=str(ann_path),
                    line_number=line_no,
                    detail=(
                        f"Box [{left}, {top}, {width}, {height}] exceeds image "
                        f"{image_width}x{image_height}; retained raw and flagged for clipping."
                    ),
                )
            )

        parsed_boxes.append(
            ExDarkRawBox(
                raw_class_name=raw_cls,
                canonical_class_name=canonical_cls,
                exdark_class_id=EXDARK_CLASS_NAME_TO_ID[canonical_cls],
                left=left,
                top=top,
                width=width,
                height=height,
                occlusion=occlusion,
                ignore=ignore,
                angle=angle,
                extra_coords=(extra_vals[0], extra_vals[1], extra_vals[2], extra_vals[3]),
                line_number=line_no,
                raw_line=raw_line,
                clipped_from_bounds=out_of_bounds,
            )
        )

    return header, parsed_boxes, issues


def _resolve_exdark_layout(
    root_dir: Path,
    *,
    images_dir: Path | None,
    annotations_dir: Path | None,
    imageclasslist_path: Path | None,
) -> tuple[Path, Path, Path | None]:
    if images_dir is not None:
        resolved_images = images_dir
    else:
        for candidate in (root_dir / "Images", root_dir / "ExDark", root_dir):
            if candidate.is_dir() and any(
                (candidate / cls_name).is_dir() for _, cls_name in (
                    (1, "Bicycle"),
                    (5, "Car"),
                    (11, "People"),
                )
            ):
                resolved_images = candidate
                break
        else:
            resolved_images = root_dir / "Images"

    if annotations_dir is not None:
        resolved_anns = annotations_dir
    else:
        for candidate in (
            root_dir / "Groundtruth",
            root_dir / "groundtruth",
            root_dir / "ExDark_Annno",
            root_dir / "Annotations",
        ):
            if candidate.is_dir():
                resolved_anns = candidate
                break
        else:
            resolved_anns = root_dir / "Groundtruth"

    resolved_list: Path | None = imageclasslist_path
    if resolved_list is None:
        for candidate in (
            resolved_anns / "imageclasslist.txt",
            root_dir / "imageclasslist.txt",
            root_dir / "Groundtruth" / "imageclasslist.txt",
            root_dir / "ExDark_Annno" / "imageclasslist.txt",
        ):
            if candidate.is_file():
                resolved_list = candidate
                break

    if not resolved_images.exists() or not resolved_images.is_dir():
        raise EvaluationError(f"ExDark images directory not found: {resolved_images}")
    if not resolved_anns.exists() or not resolved_anns.is_dir():
        raise EvaluationError(f"ExDark Groundtruth directory not found: {resolved_anns}")
    return resolved_images, resolved_anns, resolved_list


def _find_annotation_file(
    annotations_dir: Path,
    class_dir_name: str,
    image_path: Path,
) -> Path | None:
    cls_ann_dir = annotations_dir / class_dir_name
    candidates = [
        cls_ann_dir / f"{image_path.name}.txt",
        cls_ann_dir / f"{image_path.stem}.txt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def discover_exdark_dataset(
    root_dir: str | Path,
    *,
    images_dir: str | Path | None = None,
    annotations_dir: str | Path | None = None,
    imageclasslist_path: str | Path | None = None,
) -> ExDarkDiscoveryResult:
    """Discover and parse all ExDark images, ``bbGt`` files, and ``imageclasslist.txt``."""
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        raise EvaluationError(f"ExDark dataset root directory not found: {root}")

    resolved_images, resolved_anns, resolved_list = _resolve_exdark_layout(
        root,
        images_dir=Path(images_dir) if images_dir is not None else None,
        annotations_dir=Path(annotations_dir) if annotations_dir is not None else None,
        imageclasslist_path=Path(imageclasslist_path) if imageclasslist_path is not None else None,
    )

    issues: list[ExDarkAnnotationIssue] = []
    classlist_map: dict[str, ImageClassListEntry] = {}
    unique_list_entries: dict[str, ImageClassListEntry] = {}
    dup_list_entries: list[str] = []
    if resolved_list is not None:
        classlist_map, list_issues = parse_imageclasslist(resolved_list)
        issues.extend(list_issues)
        for entry in classlist_map.values():
            unique_list_entries[entry.name] = entry
        dup_list_entries = sorted(
            iss.relative_path
            for iss in list_issues
            if iss.issue_type == "duplicate_imageclasslist_entry"
        )

    # Discover images deterministically inside the 12 canonical class folders
    discovered_files: list[tuple[str, str, Path]] = []
    for class_folder in sorted(resolved_images.iterdir(), key=lambda p: p.name.lower()):
        if not class_folder.is_dir():
            continue
        canonical = _normalize_class_name(class_folder.name)
        if canonical is None:
            continue
        for file_path in sorted(class_folder.rglob("*"), key=lambda p: p.as_posix()):
            if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                rel_posix = file_path.relative_to(resolved_images).as_posix()
                discovered_files.append((rel_posix, canonical, file_path))

    discovered_files.sort(key=lambda item: item[0])
    if not discovered_files:
        raise EvaluationError(
            f"No supported ExDark images found under '{resolved_images}'."
        )

    records: list[ExDarkImageRecord] = []
    matched_entry_names: set[str] = set()
    missing_from_list: list[str] = []
    for idx, (rel_posix, primary_cls_name, img_path) in enumerate(discovered_files, start=1):
        try:
            with Image.open(img_path) as im:
                width, height = im.size
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            issues.append(
                ExDarkAnnotationIssue(
                    issue_type="unreadable_image",
                    relative_path=rel_posix,
                    file_path=str(img_path),
                    detail=f"Failed to read image header: {exc}",
                )
            )
            continue

        if width < 1 or height < 1:
            issues.append(
                ExDarkAnnotationIssue(
                    issue_type="unreadable_image",
                    relative_path=rel_posix,
                    file_path=str(img_path),
                    detail=f"Invalid image dimensions {width}x{height}.",
                )
            )
            continue

        primary_cls_id = EXDARK_CLASS_NAME_TO_ID[primary_cls_name]
        list_entry = classlist_map.get(rel_posix) or classlist_map.get(img_path.name)
        if list_entry is not None:
            matched_entry_names.add(list_entry.name)
            if list_entry.class_id != primary_cls_id:
                issues.append(
                    ExDarkAnnotationIssue(
                        issue_type="imageclasslist_mismatch",
                        relative_path=rel_posix,
                        file_path=str(resolved_list),
                        detail=(
                            f"Folder class '{primary_cls_name}' ({primary_cls_id}) differs from "
                            f"imageclasslist.txt class_id={list_entry.class_id}."
                        ),
                    )
                )
        elif resolved_list is not None:
            missing_from_list.append(rel_posix)
            issues.append(
                ExDarkAnnotationIssue(
                    issue_type="missing_imageclasslist_entry",
                    relative_path=rel_posix,
                    file_path=str(resolved_list),
                    detail=f"Image '{rel_posix}' is absent from imageclasslist.txt.",
                )
            )

        ann_path = _find_annotation_file(resolved_anns, primary_cls_name, img_path)
        if ann_path is None:
            # Also try original folder name if casing differs on disk
            ann_path = _find_annotation_file(resolved_anns, img_path.parent.name, img_path)

        header: str | None = None
        boxes: list[ExDarkRawBox] = []
        if ann_path is None:
            issues.append(
                ExDarkAnnotationIssue(
                    issue_type="missing_annotation_file",
                    relative_path=rel_posix,
                    file_path=str(resolved_anns / primary_cls_name / f"{img_path.name}.txt"),
                    detail=f"Missing bbGt annotation file for '{rel_posix}'.",
                )
            )
        else:
            header, boxes, box_issues = parse_bbgt_file(
                ann_path,
                image_width=width,
                image_height=height,
                relative_path=rel_posix,
            )
            issues.extend(box_issues)

        lighting_id = list_entry.lighting_id if list_entry is not None else None
        env_id = list_entry.environment_id if list_entry is not None else None
        split_id = list_entry.split_id if list_entry is not None else None

        records.append(
            ExDarkImageRecord(
                image_id=idx,
                file_name=img_path.name,
                relative_path=rel_posix,
                image_path=img_path,
                annotation_path=ann_path,
                width=width,
                height=height,
                primary_class_id=primary_cls_id,
                primary_class_name=primary_cls_name,
                lighting_id=lighting_id,
                lighting_name=EXDARK_LIGHTING_CONDITIONS[lighting_id] if lighting_id else None,
                environment_id=env_id,
                environment_name=EXDARK_ENVIRONMENTS[env_id] if env_id else None,
                official_split_id=split_id,
                official_split_name=EXDARK_OFFICIAL_SPLITS[split_id] if split_id else None,
                bbgt_header=header,
                boxes=boxes,
            )
        )

    unmatched_entries = sorted(set(unique_list_entries.keys()) - matched_entry_names)
    for unmatched_name in unmatched_entries:
        issues.append(
            ExDarkAnnotationIssue(
                issue_type="unmatched_imageclasslist_entry",
                relative_path=unmatched_name,
                file_path=str(resolved_list),
                detail=(
                    f"Entry '{unmatched_name}' in imageclasslist.txt has no matching "
                    "staged image file."
                ),
            )
        )

    return ExDarkDiscoveryResult(
        root_dir=root,
        images_dir=resolved_images,
        annotations_dir=resolved_anns,
        imageclasslist_path=resolved_list,
        records=records,
        issues=issues,
        imageclasslist_total_entries=len(unique_list_entries),
        imageclasslist_matched_count=len(matched_entry_names),
        imageclasslist_unmatched_entries=tuple(unmatched_entries),
        images_missing_from_imageclasslist=tuple(sorted(missing_from_list)),
        imageclasslist_duplicate_entries=tuple(dup_list_entries),
    )
