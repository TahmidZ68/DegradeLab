"""Tests for ExDark dataset audit reporting, visualizations, and CLI scripts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from degradelab.detection.exdark import (
    EXDARK_CLASSES,
    audit_and_anomaly_exdark_dataset,
    audit_exdark_dataset,
    create_synthetic_exdark_dataset,
    plot_exdark_bbox_distributions,
    plot_exdark_class_distribution,
    plot_exdark_lighting_gallery,
    plot_exdark_samples_with_boxes,
)


def test_exdark_audit_report_and_markdown_export(tmp_path: Path) -> None:
    root = create_synthetic_exdark_dataset(
        tmp_path / "exdark_audit_src",
        classes=EXDARK_CLASSES[:4],
        images_per_class=3,
        image_size=(128, 160),
        seed=42,
        include_edge_cases=True,
    )
    # Add an empty bbGt annotation (header only) to test 0-box anomaly detection
    empty_ann = root / "Groundtruth" / "Boat" / "2015_00004.jpg.txt"
    empty_ann.write_text("% bbGt version=3\n", encoding="utf-8")

    report, anomaly, records = audit_and_anomaly_exdark_dataset(
        root,
        split_strategy="official",
        split_seed=42,
    )
    assert report.total_images == 12
    assert len(records) == 12
    assert anomaly.out_of_bounds_count == 1
    assert anomaly.zero_box_images_count == 1
    assert anomaly.zero_box_images[0].relative_path == "Boat/2015_00004.jpg"
    assert anomaly.imageclasslist_matched_count == 12
    assert sum(report.lighting_condition_distribution.values()) == 12
    assert report.split_statistics.overlap_count == 0
    assert "out_of_bounds_bbox" in report.issue_counts
    assert "non_positive_bbox" in report.issue_counts

    json_path = report.save_json(tmp_path / "audit.json")
    md_path = report.save_markdown(tmp_path / "audit.md")
    anom_json = anomaly.save_json(tmp_path / "anomaly.json")
    anom_md = anomaly.save_markdown(tmp_path / "anomaly.md")
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["total_images"] == 12
    assert "ExDark Dataset Audit Report" in md_path.read_text(encoding="utf-8")
    assert json.loads(anom_json.read_text(encoding="utf-8"))["zero_box_images_count"] == 1
    assert "ExDark Annotation Anomaly & Integrity Report" in anom_md.read_text(encoding="utf-8")


def test_exdark_visualizations_and_cli_scripts(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from experiments.exdark_audit import main as audit_cli_main
    from experiments.exdark_visualize import main as viz_cli_main

    root = create_synthetic_exdark_dataset(
        tmp_path / "exdark_viz_src",
        classes=EXDARK_CLASSES[:4],
        images_per_class=3,
        image_size=(128, 160),
        seed=42,
    )
    report, records = audit_exdark_dataset(root)

    p1 = plot_exdark_samples_with_boxes(
        records,
        max_samples=4,
        output_path=tmp_path / "samples.png",
    )
    p2 = plot_exdark_lighting_gallery(records, output_path=tmp_path / "lighting.png")
    p3 = plot_exdark_class_distribution(report, output_path=tmp_path / "classes.png")
    p4 = plot_exdark_bbox_distributions(records, output_path=tmp_path / "bboxes.png")
    assert p1 is not None and (tmp_path / "samples.png").exists()
    assert p2 is not None and (tmp_path / "lighting.png").exists()
    assert p3 is not None and (tmp_path / "classes.png").exists()
    assert p4 is not None and (tmp_path / "bboxes.png").exists()

    audit_out = tmp_path / "cli_audit"
    audit_res = audit_cli_main(
        ["--exdark-root", str(root), "--output-dir", str(audit_out), "--overwrite"]
    )
    assert audit_res["total_images"] == 12
    assert (audit_out / "exdark_audit_report.json").exists()
    assert (audit_out / "exdark_anomaly_report.json").exists()
    assert (audit_out / "category_mapping_report.md").exists()
    assert (audit_out / "coco_splits" / "train.json").exists()

    viz_out = tmp_path / "cli_viz"
    viz_res = viz_cli_main(
        ["--exdark-root", str(root), "--output-dir", str(viz_out), "--overwrite"]
    )
    for fig_path in viz_res["figures"].values():
        assert Path(fig_path).exists()
