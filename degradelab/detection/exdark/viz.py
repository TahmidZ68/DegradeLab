"""Headless Matplotlib visualizations for ExDark annotations, illumination, and distributions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from degradelab.detection.exdark.audit import ExDarkAuditReport
from degradelab.detection.exdark.constants import EXDARK_LIGHTING_CONDITIONS
from degradelab.detection.exdark.parser import ExDarkImageRecord
from degradelab.utils.io import load_image
from degradelab.visualization._backend import (
    PUBLICATION_RC,
    create_publication_figure,
    import_matplotlib,
    save_figure,
)

_BOX_PALETTE: tuple[str, ...] = (
    "#ff595e",
    "#ffca3a",
    "#8ac926",
    "#1982c4",
    "#6a4c93",
    "#ff924c",
    "#2ec4b6",
    "#e71d36",
    "#4cc9f0",
    "#f72585",
    "#b5e48c",
    "#ffd166",
)


def _draw_boxes_on_axis(ax: Any, record: ExDarkImageRecord, mpl: Any) -> None:
    img = load_image(record.image_path, mode="rgb")
    ax.imshow(img)
    for box in record.boxes:
        x1 = max(0.0, min(float(record.width), box.left))
        y1 = max(0.0, min(float(record.height), box.top))
        x2 = max(0.0, min(float(record.width), box.left + box.width))
        y2 = max(0.0, min(float(record.height), box.top + box.height))
        w = x2 - x1
        h = y2 - y1
        if w <= 0.0 or h <= 0.0:
            continue
        color = _BOX_PALETTE[(box.exdark_class_id - 1) % len(_BOX_PALETTE)]
        rect = mpl.patches.Rectangle(
            (x1, y1),
            w,
            h,
            linewidth=1.8,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            x1 + 2,
            max(8.0, y1 - 3),
            box.canonical_class_name,
            color="white",
            fontsize=8,
            bbox={"facecolor": color, "alpha": 0.75, "pad": 1.2, "edgecolor": "none"},
        )
    ax.set_xticks([])
    ax.set_yticks([])


def plot_exdark_samples_with_boxes(
    records: Sequence[ExDarkImageRecord],
    *,
    max_samples: int = 6,
    ncols: int = 3,
    output_path: str | Path | None = None,
    dpi: int = 150,
    overwrite: bool = False,
) -> Any:
    """Plot a grid of ExDark images overlaid with their parsed bounding boxes."""
    if not records:
        raise ValueError("Cannot plot empty ExDark records.")
    mpl, _, _ = import_matplotlib()
    chosen = list(records[: max(1, max_samples)])
    cols = max(1, min(ncols, len(chosen)))
    rows = math.ceil(len(chosen) / cols)

    with mpl.rc_context(PUBLICATION_RC):
        _, fig, axes = create_publication_figure(
            rows,
            cols,
            figsize=(3.8 * cols, 3.4 * rows),
        )
        flat_axes = [axes] if rows * cols == 1 else list(np.asarray(axes).ravel())
        for ax, rec in zip(flat_axes, chosen, strict=False):
            _draw_boxes_on_axis(ax, rec, mpl)
            light = rec.lighting_name or "Unknown"
            ax.set_title(f"{rec.primary_class_name} | {light}\n{rec.file_name}", fontsize=9)
        for ax in flat_axes[len(chosen) :]:
            ax.axis("off")
        fig.suptitle("ExDark Ground-Truth Bounding Box Samples", fontweight="bold")
        if output_path is not None:
            save_figure(fig, output_path, dpi=dpi, overwrite=overwrite)
    return fig


def plot_exdark_lighting_gallery(
    records: Sequence[ExDarkImageRecord],
    *,
    output_path: str | Path | None = None,
    dpi: int = 150,
    overwrite: bool = False,
) -> Any:
    """Plot one representative image with bounding boxes per available lighting condition."""
    if not records:
        raise ValueError("Cannot plot lighting gallery from empty records.")
    mpl, _, _ = import_matplotlib()

    by_lighting: dict[str, ExDarkImageRecord] = {}
    for rec in records:
        key = rec.lighting_name or "Unknown"
        by_lighting.setdefault(key, rec)

    ordered_keys = [
        name for _, name in sorted(EXDARK_LIGHTING_CONDITIONS.items()) if name in by_lighting
    ]
    for extra_key in sorted(by_lighting.keys()):
        if extra_key not in ordered_keys:
            ordered_keys.append(extra_key)

    chosen = [by_lighting[k] for k in ordered_keys]
    cols = min(5, max(1, len(chosen)))
    rows = math.ceil(len(chosen) / cols)

    with mpl.rc_context(PUBLICATION_RC):
        _, fig, axes = create_publication_figure(
            rows,
            cols,
            figsize=(3.4 * cols, 3.2 * rows),
        )
        flat_axes = [axes] if rows * cols == 1 else list(np.asarray(axes).ravel())
        for ax, light_name, rec in zip(flat_axes, ordered_keys, chosen, strict=False):
            _draw_boxes_on_axis(ax, rec, mpl)
            ax.set_title(f"{light_name} ({rec.primary_class_name})", fontsize=9)
        for ax in flat_axes[len(chosen) :]:
            ax.axis("off")
        fig.suptitle("ExDark Illumination Conditions Gallery", fontweight="bold")
        if output_path is not None:
            save_figure(fig, output_path, dpi=dpi, overwrite=overwrite)
    return fig


def plot_exdark_class_distribution(
    audit_report: ExDarkAuditReport,
    *,
    output_path: str | Path | None = None,
    dpi: int = 150,
    overwrite: bool = False,
) -> Any:
    """Plot per-class image counts and object bounding-box instance counts."""
    mpl, _, _ = import_matplotlib()
    classes = sorted(
        set(audit_report.per_class_image_distribution.keys())
        | set(audit_report.per_class_object_distribution.keys())
    )
    img_counts = [audit_report.per_class_image_distribution.get(c, 0) for c in classes]
    obj_counts = [audit_report.per_class_object_distribution.get(c, 0) for c in classes]
    x = np.arange(len(classes))
    bar_w = 0.38

    with mpl.rc_context(PUBLICATION_RC):
        _, fig, ax = create_publication_figure(1, 1, figsize=(10.0, 4.6))
        ax.bar(
            x - bar_w / 2,
            img_counts,
            width=bar_w,
            label="Images (Primary Class)",
            color="#2b6cb0",
        )
        ax.bar(
            x + bar_w / 2,
            obj_counts,
            width=bar_w,
            label="Object Bounding Boxes",
            color="#dd6b20",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=30, ha="right")
        ax.set_ylabel("Count")
        ax.set_title("ExDark Per-Class Image and Bounding-Box Distribution", fontweight="bold")
        ax.legend()
        if output_path is not None:
            save_figure(fig, output_path, dpi=dpi, overwrite=overwrite)
    return fig


def plot_exdark_bbox_distributions(
    records: Sequence[ExDarkImageRecord],
    *,
    output_path: str | Path | None = None,
    dpi: int = 150,
    overwrite: bool = False,
) -> Any:
    """Plot bounding-box width/height scatter and COCO area-bucket distribution."""
    mpl, _, _ = import_matplotlib()
    widths: list[float] = []
    heights: list[float] = []
    areas: list[float] = []

    for rec in records:
        for box in rec.boxes:
            x1 = max(0.0, min(float(rec.width), box.left))
            y1 = max(0.0, min(float(rec.height), box.top))
            x2 = max(0.0, min(float(rec.width), box.left + box.width))
            y2 = max(0.0, min(float(rec.height), box.top + box.height))
            w = x2 - x1
            h = y2 - y1
            if w > 0.0 and h > 0.0:
                widths.append(w)
                heights.append(h)
                areas.append(w * h)

    with mpl.rc_context(PUBLICATION_RC):
        _, fig, axes = create_publication_figure(1, 2, figsize=(10.5, 4.3))
        ax_wh, ax_area = axes[0], axes[1]

        if widths:
            ax_wh.scatter(widths, heights, alpha=0.55, s=16, color="#2b6cb0", edgecolors="none")
        ax_wh.set_xlabel("Box Width (px)")
        ax_wh.set_ylabel("Box Height (px)")
        ax_wh.set_title("Bounding-Box Width vs. Height")

        small = sum(1 for a in areas if a < 32.0 * 32.0)
        medium = sum(1 for a in areas if 32.0 * 32.0 <= a < 96.0 * 96.0)
        large = sum(1 for a in areas if a >= 96.0 * 96.0)
        ax_area.bar(
            ["Small (<32^2)", "Medium", "Large (>=96^2)"],
            [small, medium, large],
            color=["#38a169", "#3182ce", "#805ad5"],
        )
        ax_area.set_ylabel("Box Count")
        ax_area.set_title("COCO Scale Bucket Distribution")

        fig.suptitle("ExDark Bounding-Box Size Distributions", fontweight="bold")
        if output_path is not None:
            save_figure(fig, output_path, dpi=dpi, overwrite=overwrite)
    return fig
