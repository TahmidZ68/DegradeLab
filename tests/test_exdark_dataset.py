"""Tests for ExDark bbGt parsing, COCO category mapping, splits, and detector compatibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from degradelab import EvaluationError
from degradelab.detection import (
    ModelConfig,
    assert_valid_boxes,
    build_faster_rcnn_detector,
    detection_collate_fn,
    evaluate_coco_detections,
)
from degradelab.detection.exdark import (
    EXDARK_CLASSES,
    ExDarkDetectionDataset,
    ExDarkImageRecord,
    SplitName,
    assign_exdark_splits,
    build_exdark_category_mapping,
    create_synthetic_exdark_dataset,
    discover_exdark_dataset,
    export_exdark_coco_splits,
    filter_coco_predictions_to_mapped,
    generate_exdark_coco_mapping_report,
    parse_bbgt_file,
    verify_zero_split_leakage,
)
from degradelab.utils.io import save_image


def test_exdark_bbgt_parsing_and_invalid_annotation_handling(tmp_path: Path) -> None:
    root = create_synthetic_exdark_dataset(
        tmp_path / "exdark_parse",
        classes=EXDARK_CLASSES[:3],
        images_per_class=2,
        image_size=(120, 160),
        seed=42,
        include_edge_cases=True,
    )

    # Inject malformed line, unknown class, and missing annotation file to verify resilience
    bad_txt = root / "Groundtruth" / "Bicycle" / "2015_00001.jpg.txt"
    bad_txt.write_text(
        bad_txt.read_text(encoding="utf-8")
        + "UnknownObj 10 10 20 20 0 0 0 0 0 0 0\n"
        + "Car bad_coord 10 20 20\n"
        + "Car 10 10\n",
        encoding="utf-8",
    )
    missing_ann = root / "Groundtruth" / "Boat" / "2015_00003.jpg.txt"
    missing_ann.unlink()

    discovery = discover_exdark_dataset(root)
    assert len(discovery.records) == 6
    issue_types = {iss.issue_type for iss in discovery.issues}
    assert {
        "unknown_class",
        "malformed_bbgt_line",
        "non_positive_bbox",
        "out_of_bounds_bbox",
        "missing_annotation_file",
    }.issubset(issue_types)

    # Check raw bbGt attributes preserved
    first_rec = discovery.records[0]
    assert first_rec.bbgt_header == "% bbGt version=3"
    assert first_rec.lighting_name is not None
    assert first_rec.environment_name in ("Indoor", "Outdoor")
    assert first_rec.official_split_name in ("train", "val", "test")

    # Direct parse_bbgt_file check
    header, boxes, _ = parse_bbgt_file(
        root / "Groundtruth" / "Bicycle" / "2015_00002.jpg.txt",
        image_width=160,
        image_height=120,
        relative_path="Bicycle/2015_00002.jpg",
    )
    assert header == "% bbGt version=3"
    assert any(b.clipped_from_bounds for b in boxes)

    # Verify ExDark/ + ExDark_Annno/ folder layout auto-detection
    alt_root = tmp_path / "exdark_alt_layout"
    alt_root.mkdir()
    (root / "Images").rename(alt_root / "ExDark")
    (root / "Groundtruth").rename(alt_root / "ExDark_Annno")
    alt_discovery = discover_exdark_dataset(alt_root)
    assert len(alt_discovery.records) == 6


def test_exdark_coco_category_mapping_and_ambiguity_report(tmp_path: Path) -> None:
    full_report = generate_exdark_coco_mapping_report(exclude_ambiguous=False)
    assert full_report.total_exdark_classes == 12
    assert full_report.mapped_classes_count == 12
    assert full_report.unmapped_coco_foreground_classes == 68
    by_name = {entry.exdark_name: entry for entry in full_report.entries}
    assert by_name["People"].coco_name == "person" and by_name["People"].coco_id == 1
    assert by_name["Motorbike"].coco_name == "motorcycle" and by_name["Motorbike"].coco_id == 4
    assert by_name["Table"].coco_name == "dining table" and by_name["Table"].is_ambiguous is True
    assert by_name["Cup"].coco_name == "cup" and by_name["Cup"].is_ambiguous is True

    strict_report = generate_exdark_coco_mapping_report(exclude_ambiguous=True)
    assert strict_report.mapped_classes_count == 10
    assert set(strict_report.excluded_ambiguous_classes) == {"Cup", "Table"}

    md_path = full_report.save_markdown(tmp_path / "mapping.md")
    json_path = full_report.save_json(tmp_path / "mapping.json")
    assert "dining table" in md_path.read_text(encoding="utf-8")
    assert "motorcycle" in json_path.read_text(encoding="utf-8")

    exdark_map = build_exdark_category_mapping(label_space="exdark")
    assert exdark_map.num_classes == 13
    coco_map = build_exdark_category_mapping(label_space="coco")
    assert coco_map.cat_id_to_label[67] == 67  # dining table


def test_exdark_reproducible_splits_and_zero_leakage(tmp_path: Path) -> None:
    root = create_synthetic_exdark_dataset(
        tmp_path / "exdark_splits",
        classes=EXDARK_CLASSES[:4],
        images_per_class=6,
        seed=7,
    )
    discovery = discover_exdark_dataset(root)

    splits_a, summary_a = assign_exdark_splits(discovery.records, strategy="stratified", seed=42)
    splits_b, _summary_b = assign_exdark_splits(discovery.records, strategy="stratified", seed=42)
    assert summary_a.overlap_count == 0
    assert sum(summary_a.split_counts.values()) == len(discovery.records)
    assert [r.relative_path for r in splits_a["train"]] == [
        r.relative_path for r in splits_b["train"]
    ]
    assert [r.relative_path for r in splits_a["val"]] == [
        r.relative_path for r in splits_b["val"]
    ]

    # Official split strategy preserves imageclasslist.txt assignments and records protocol flag
    official_splits, official_summary = assign_exdark_splits(discovery.records, strategy="official")
    assert official_summary.overlap_count == 0
    assert official_summary.seed is None
    assert official_summary.official_protocol_expected == {"train": 3000, "val": 1800, "test": 2563}
    assert official_summary.official_protocol_matches is False
    assert sum(len(v) for v in official_splits.values()) == len(discovery.records)

    # Leakage guard detects duplicated records across splits
    leaked: dict[SplitName, list[ExDarkImageRecord]] = {
        "train": [discovery.records[0]],
        "val": [discovery.records[0]],
        "test": [discovery.records[1]],
    }
    with pytest.raises(EvaluationError, match="leaked"):
        verify_zero_split_leakage(leaked)

    # Non-destructive COCO split export
    exported, _ = export_exdark_coco_splits(
        discovery.records,
        tmp_path / "coco_export",
        strategy="stratified",
        seed=42,
        label_space="coco",
    )
    assert exported["train"].exists()
    assert exported["val"].exists()
    assert exported["test"].exists()
    assert (tmp_path / "coco_export" / "split_manifest.json").exists()


def test_exdark_dataset_adapter_and_faster_rcnn_compatibility(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("pycocotools")

    # Include People, Motorbike, Table, Bicycle to exercise semantic mappings
    chosen_classes = [
        (1, "Bicycle"),
        (10, "Motorbike"),
        (11, "People"),
        (12, "Table"),
    ]
    root = create_synthetic_exdark_dataset(
        tmp_path / "exdark_det",
        classes=chosen_classes,
        images_per_class=5,
        image_size=(128, 160),
        seed=42,
    )

    # 1. Native ExDark 12-class training mode
    ds_native = ExDarkDetectionDataset(
        root,
        split="train",
        split_strategy="stratified",
        split_seed=42,
        label_space="exdark",
    )
    assert ds_native.num_classes == 13
    img_t, tgt = ds_native[0]
    assert tuple(img_t.shape) == (3, 128, 160)
    assert_valid_boxes(tgt["boxes"], image_width=160, image_height=128)
    assert all(1 <= int(lbl) <= 12 for lbl in tgt["labels"].tolist())

    batch_imgs, batch_tgts = detection_collate_fn([ds_native[0], ds_native[1]])
    det_native = build_faster_rcnn_detector(
        ModelConfig(
            architecture="fasterrcnn_resnet50_fpn",
            pretrained=False,
            pretrained_backbone=False,
            min_size=128,
            max_size=160,
        ),
        num_classes=ds_native.num_classes,
        device="cpu",
    )
    losses = det_native.forward_losses(batch_imgs, batch_tgts)
    assert torch.isfinite(sum(losses.values()))

    # 2. COCO-aligned 91-slot mode compatible with pretrained COCO heads
    ds_coco = ExDarkDetectionDataset(
        root,
        split="val",
        split_strategy="stratified",
        split_seed=42,
        label_space="coco",
    )
    assert ds_coco.num_classes == 91
    det_coco = build_faster_rcnn_detector(
        ModelConfig(
            architecture="fasterrcnn_resnet50_fpn",
            pretrained=False,
            pretrained_backbone=False,
            num_classes=91,
            min_size=128,
            max_size=160,
        ),
        num_classes=ds_coco.num_classes,
        device="cpu",
    )
    val_imgs, val_tgts = detection_collate_fn([ds_coco[i] for i in range(len(ds_coco))])
    raw_preds = det_coco.predict(val_imgs)
    preds_with_ids = [
        {**pred, "image_id": tgt["image_id"]}
        for pred, tgt in zip(raw_preds, val_tgts, strict=True)
    ]
    mapped_preds = filter_coco_predictions_to_mapped(preds_with_ids, ds_coco.category_mapping)
    metrics = evaluate_coco_detections(
        ds_coco.raw_coco,
        mapped_preds,
        category_mapping=ds_coco.category_mapping,
        image_ids=[int(t["image_id"].item()) for t in val_tgts],
    )
    assert 0.0 <= metrics.ap <= 1.0
    assert 0.0 <= metrics.ap50 <= 1.0
    assert 0.0 <= metrics.ap75 <= 1.0

    # Corrupt image file does not crash discovery and is recorded in issues
    corrupt_img = root / "Images" / "Bicycle" / "broken.jpg"
    save_image(np.zeros((32, 32, 3), dtype=np.uint8), corrupt_img)
    corrupt_img.write_bytes(b"not-a-valid-jpeg")
    res_with_bad = discover_exdark_dataset(root)
    assert any(iss.issue_type == "unreadable_image" for iss in res_with_bad.issues)


def test_imageclasslist_metadata_matching_duplicates_and_unmatched(tmp_path: Path) -> None:
    root = create_synthetic_exdark_dataset(
        tmp_path / "exdark_meta",
        classes=EXDARK_CLASSES[:2],
        images_per_class=2,
        seed=11,
    )
    list_path = root / "Groundtruth" / "imageclasslist.txt"
    lines = list_path.read_text(encoding="utf-8").splitlines()
    # Keep header + first 3 entries, duplicate entry 1, add unmatched phantom entry, drop entry 4
    modified = [
        lines[0],
        lines[1],
        lines[1],
        lines[2],
        "2015_99999.jpg 1 2 1 1",
        f"{lines[3].split()[0]} 1 99 1 1",  # invalid lighting_id=99 -> missing_metadata_column
    ]
    list_path.write_text("\n".join(modified) + "\n", encoding="utf-8")

    res = discover_exdark_dataset(root)
    assert list(res.imageclasslist_duplicate_entries) == [lines[1].split()[0]]
    assert "2015_99999.jpg" in res.imageclasslist_unmatched_entries
    assert len(res.images_missing_from_imageclasslist) == 1
    issue_types = {iss.issue_type for iss in res.issues}
    assert {
        "duplicate_imageclasslist_entry",
        "unmatched_imageclasslist_entry",
        "missing_imageclasslist_entry",
        "missing_metadata_column",
    }.issubset(issue_types)
