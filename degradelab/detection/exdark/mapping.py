"""Explicit ExDark-to-COCO category mapping and mapping report generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from degradelab.detection.dataset import CategoryMapping
from degradelab.detection.exdark.constants import (
    EXDARK_TO_COCO_SPECS,
    ExDarkCocoCategorySpec,
)
from degradelab.utils.metadata import atomic_write_text

LabelSpace = Literal["exdark", "coco"]
COCO_TOTAL_FOREGROUND_CLASSES = 80
COCO_TOTAL_MODEL_CLASSES = 91


class ExDarkCocoMappingReport(BaseModel):
    """Structured audit report documenting ExDark-to-COCO taxonomy alignment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_dataset: str = "ExDark"
    target_taxonomy: str = "COCO-2017 (Torchvision 91-slot category indexing)"
    total_exdark_classes: int
    mapped_classes_count: int
    excluded_ambiguous_classes: list[str]
    unmapped_coco_foreground_classes: int
    entries: list[ExDarkCocoCategorySpec]
    warnings: list[str]

    def to_markdown(self) -> str:
        """Render a human-readable Markdown table and semantic caveat summary."""
        lines = [
            "# ExDark to COCO Category Mapping Report",
            "",
            f"- **Source Dataset:** {self.source_dataset} ({self.total_exdark_classes} classes)",
            f"- **Target Taxonomy:** {self.target_taxonomy}",
            f"- **Mapped ExDark Classes:** {self.mapped_classes_count}",
            (
                "- **Excluded Ambiguous Classes:** "
                f"{', '.join(self.excluded_ambiguous_classes) or 'None'}"
            ),
            (
                "- **Unmapped COCO Foreground Classes:** "
                f"{self.unmapped_coco_foreground_classes} of {COCO_TOTAL_FOREGROUND_CLASSES}"
            ),
            "",
            (
                "| ExDark ID | ExDark Name | COCO ID | COCO Name | "
                "Match Type | Ambiguous | Rationale |"
            ),
            "| :---: | :--- | :---: | :--- | :--- | :---: | :--- |",
        ]
        for entry in self.entries:
            lines.append(
                f"| {entry.exdark_id} | `{entry.exdark_name}` | {entry.coco_id} | "
                f"`{entry.coco_name}` | `{entry.match_type}` | "
                f"{'Yes' if entry.is_ambiguous else 'No'} | {entry.rationale} |"
            )

        if self.warnings:
            lines.extend(["", "## Semantic & Evaluation Warnings", ""])
            for warn in self.warnings:
                lines.append(f"- {warn}")
        return "\n".join(lines) + "\n"

    def save_json(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write mapping report as formatted JSON."""
        return atomic_write_text(
            path,
            json.dumps(self.model_dump(mode="json"), indent=2) + "\n",
            overwrite=overwrite,
        )

    def save_markdown(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write mapping report as Markdown."""
        return atomic_write_text(path, self.to_markdown(), overwrite=overwrite)


def generate_exdark_coco_mapping_report(
    *,
    exclude_ambiguous: bool = False,
) -> ExDarkCocoMappingReport:
    """Build an explicit ExDark-to-COCO mapping report without silent coercions."""
    selected = [
        spec
        for spec in EXDARK_TO_COCO_SPECS
        if not (exclude_ambiguous and spec.is_ambiguous)
    ]
    excluded = [
        spec.exdark_name
        for spec in EXDARK_TO_COCO_SPECS
        if exclude_ambiguous and spec.is_ambiguous
    ]
    warnings = [
        "Lexical synonymy: ExDark 'People' maps to COCO 'person' (ID 1) and "
        "'Motorbike' maps to COCO 'motorcycle' (ID 4).",
        "Semantic broadening caveat: ExDark 'Table' maps to COCO 'dining table' (ID 67), "
        "which may under-recall desks, coffee tables, or workbenches under zero-shot COCO weights.",
        "Granularity caveat: ExDark 'Cup' maps to COCO 'cup' (ID 47), whereas COCO separates "
        "'wine glass' (ID 46) and 'bowl' (ID 51).",
        "Zero-shot COCO evaluation caveat: 68 COCO foreground classes have no ExDark ground truth "
        "and should be filtered to the mapped COCO category IDs during evaluation.",
    ]
    return ExDarkCocoMappingReport(
        total_exdark_classes=len(EXDARK_TO_COCO_SPECS),
        mapped_classes_count=len(selected),
        excluded_ambiguous_classes=excluded,
        unmapped_coco_foreground_classes=COCO_TOTAL_FOREGROUND_CLASSES - len(selected),
        entries=selected,
        warnings=warnings,
    )


def build_exdark_category_mapping(
    *,
    label_space: LabelSpace = "exdark",
    exclude_ambiguous: bool = False,
) -> CategoryMapping:
    """Create a ``CategoryMapping`` for either native ExDark ``1..12`` or COCO IDs.

    Args:
        label_space:
            - ``"exdark"``: Uses ExDark IDs mapped contiguously to ``1..K`` (background ``0``).
            - ``"coco"``: Maps ExDark classes directly to official COCO 91-slot IDs
              so COCO-pretrained Faster R-CNN heads can run without replacing the classifier.
        exclude_ambiguous: Omit semantic-broadening classes (``Cup``, ``Table``) when True.
    """
    specs = [
        spec
        for spec in EXDARK_TO_COCO_SPECS
        if not (exclude_ambiguous and spec.is_ambiguous)
    ]

    if label_space == "exdark":
        cat_id_to_label: dict[int, int] = {}
        label_to_cat_id: dict[int, int] = {}
        label_to_name: dict[int, str] = {}
        coco_categories: list[dict[str, Any]] = []
        for idx, spec in enumerate(specs, start=1):
            cat_id_to_label[spec.exdark_id] = idx
            label_to_cat_id[idx] = spec.exdark_id
            label_to_name[idx] = spec.exdark_name
            coco_categories.append(
                {
                    "id": spec.exdark_id,
                    "name": spec.exdark_name,
                    "supercategory": "exdark",
                }
            )
        return CategoryMapping(
            cat_id_to_label=cat_id_to_label,
            label_to_cat_id=label_to_cat_id,
            label_to_name=label_to_name,
            coco_categories=coco_categories,
        )

    if label_space == "coco":
        # Keys of cat_id_to_label represent canonical COCO category IDs emitted in COCO JSON.
        cat_id_to_label = {spec.coco_id: spec.coco_id for spec in specs}
        label_to_cat_id = {spec.coco_id: spec.coco_id for spec in specs}
        label_to_name = {spec.coco_id: spec.coco_name for spec in specs}
        coco_categories = [
            {
                "id": spec.coco_id,
                "name": spec.coco_name,
                "supercategory": "coco_mapped_from_exdark",
            }
            for spec in sorted(specs, key=lambda s: s.coco_id)
        ]
        return CategoryMapping(
            cat_id_to_label=cat_id_to_label,
            label_to_cat_id=label_to_cat_id,
            label_to_name=label_to_name,
            coco_categories=coco_categories,
        )

    raise ValueError(f"Unsupported label_space '{label_space}'. Expected 'exdark' or 'coco'.")
