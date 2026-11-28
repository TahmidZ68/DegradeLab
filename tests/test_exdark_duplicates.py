"""Tests for ExDark duplicates, group-aware splits, COCO overlap, and empty-image policy."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from degradelab.detection.exdark import (
    BBOX_ANOMALY_POLICY,
    EXDARK_CLASSES,
    ExDarkDetectionDataset,
    SplitName,
    analyze_exact_duplicates,
    analyze_near_duplicates,
    assign_duplicate_aware_splits,
    audit_coco_pretraining_overlap,
    build_exdark_anomaly_report,
    create_synthetic_exdark_dataset,
    discover_exdark_dataset,
    export_duplicate_aware_splits,
    export_exdark_coco_splits,
    verify_zero_group_leakage,
)


def _write_textured_image(path: Path, *, size: tuple[int, int] = (128, 160), seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    base = 120.0 * xx + 90.0 * yy + 35.0 * np.sin(8.0 * xx) * np.cos(6.0 * yy)
    noise = rng.normal(0.0, 18.0, size=(h, w))
    raw = base[:, :, None] + noise[:, :, None] + np.array([10.0, 25.0, 45.0])
    img = np.clip(raw, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    path.write_bytes(encoded.tobytes())


def test_exact_duplicate_grouping_and_annotation_diffs(tmp_path: Path) -> None:
    root = create_synthetic_exdark_dataset(
        tmp_path / "exdark_exact",
        classes=EXDARK_CLASSES[:4],
        images_per_class=3,
        image_size=(128, 160),
        seed=11,
    )
    # Force an exact byte copy across splits (train -> val) with divergent class annotations
    src_img = root / "Images" / "Bicycle" / "2015_00001.jpg"
    dst_img = root / "Images" / "Boat" / "2015_00004.jpg"
    dst_img.write_bytes(src_img.read_bytes())

    ann_a = root / "Groundtruth" / "Bicycle" / "2015_00001.jpg.txt"
    ann_b = root / "Groundtruth" / "Boat" / "2015_00004.jpg.txt"
    ann_a.write_text("% bbGt version=3\nBicycle 10 10 40 40 0 0 0 0 0 0 0\n", encoding="utf-8")
    ann_b.write_text(
        "% bbGt version=3\nBoat 12 12 38 38 0 0 0 0 0 0 0\nPeople 50 20 20 50 0 0 0 0 0 0 0\n",
        encoding="utf-8",
    )

    # Ensure distinct official splits in imageclasslist.txt for those two images
    meta_file = root / "Groundtruth" / "imageclasslist.txt"
    lines = meta_file.read_text(encoding="utf-8").splitlines()
    updated = []
    for line in lines:
        if line.startswith("2015_00001.jpg "):
            updated.append("2015_00001.jpg 1 1 1 1")
        elif line.startswith("2015_00004.jpg "):
            updated.append("2015_00004.jpg 2 1 1 2")
        else:
            updated.append(line)
    meta_file.write_text("\n".join(updated) + "\n", encoding="utf-8")

    discovery = discover_exdark_dataset(root)
    report = analyze_exact_duplicates(discovery.records, dataset_root=root)

    assert report.total_images == 12
    assert report.duplicate_group_count >= 1
    cross_groups = [g for g in report.groups if g.crosses_official_split]
    assert len(cross_groups) == 1
    grp = cross_groups[0]
    assert grp.member_count == 2
    assert grp.splits_represented == ["train", "val"]
    assert grp.annotations_identical is False
    assert grp.class_labels_identical is False
    assert grp.boxes_identical is False
    assert report.groups_with_annotation_differences >= 1

    json_out = report.save_json(tmp_path / "exact.json")
    md_out = report.save_markdown(tmp_path / "exact.md")
    assert json.loads(json_out.read_text(encoding="utf-8"))["cross_split_group_count"] >= 1
    assert "Bicycle/2015_00001.jpg" in md_out.read_text(encoding="utf-8")


def test_near_duplicate_detection_and_false_positive_separation(tmp_path: Path) -> None:
    root = create_synthetic_exdark_dataset(
        tmp_path / "exdark_near",
        classes=EXDARK_CLASSES[:3],
        images_per_class=2,
        image_size=(128, 160),
        seed=23,
    )
    img_a = root / "Images" / "Bicycle" / "2015_00001.jpg"
    img_b = root / "Images" / "Boat" / "2015_00003.jpg"
    _write_textured_image(img_a, size=(128, 160), seed=99)

    # Create a resized & re-encoded near-duplicate with different SHA-256
    loaded = cv2.imread(str(img_a))
    assert loaded is not None
    resized = cv2.resize(loaded, (96, 76), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    assert ok
    img_b.write_bytes(buf.tobytes())
    assert img_a.read_bytes() != img_b.read_bytes()

    discovery = discover_exdark_dataset(root)
    report = analyze_near_duplicates(discovery.records, dataset_root=root)

    pair_keys = {tuple(sorted((p.path_a, p.path_b))): p for p in report.pairs}
    target_key = ("Bicycle/2015_00001.jpg", "Boat/2015_00003.jpg")
    assert target_key in pair_keys
    assert pair_keys[target_key].classification == "confirmed_near_duplicate"
    assert pair_keys[target_key].pixel_correlation >= 0.74
    assert report.confirmed_pair_count >= 1
    assert any(set(target_key).issubset(set(g)) for g in report.confirmed_groups)

    # Test manual false-positive triage override
    overridden = analyze_near_duplicates(
        discovery.records,
        dataset_root=root,
        manual_verdicts={target_key: "false_positive"},
    )
    overridden_map = {tuple(sorted((p.path_a, p.path_b))): p for p in overridden.pairs}
    assert overridden_map[target_key].classification == "false_positive"
    assert overridden.false_positive_pair_count >= 1

    md_text = report.save_markdown(tmp_path / "near.md").read_text(encoding="utf-8")
    assert "ExDark Perceptual-Hash Near-Duplicate Audit Report" in md_text


def test_duplicate_aware_split_isolation_determinism_and_manifest(tmp_path: Path) -> None:
    root = create_synthetic_exdark_dataset(
        tmp_path / "exdark_group_split",
        classes=EXDARK_CLASSES[:4],
        images_per_class=6,
        image_size=(128, 160),
        seed=31,
    )
    # Create one exact duplicate pair and one resized near-duplicate pair
    exact_a = root / "Images" / "Bicycle" / "2015_00001.jpg"
    exact_b = root / "Images" / "Boat" / "2015_00007.jpg"
    exact_b.write_bytes(exact_a.read_bytes())

    near_a = root / "Images" / "Bottle" / "2015_00013.jpg"
    near_b = root / "Images" / "Bus" / "2015_00019.jpg"
    _write_textured_image(near_a, size=(128, 160), seed=55)
    arr = cv2.imread(str(near_a))
    assert arr is not None
    resized = cv2.resize(arr, (96, 76), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok
    near_b.write_bytes(buf.tobytes())

    discovery = discover_exdark_dataset(root)
    splits_1, manifest_1 = assign_duplicate_aware_splits(
        discovery.records, dataset_root=root, seed=42
    )
    splits_2, manifest_2 = assign_duplicate_aware_splits(
        discovery.records, dataset_root=root, seed=42
    )

    assert manifest_1.split_label == "custom_research_duplicate_aware_split_not_official"
    assert "NOT AN OFFICIAL EXDARK SPLIT" in manifest_1.notice
    assert manifest_1.image_overlap_count == 0
    assert manifest_1.group_overlap_count == 0
    assert sum(manifest_1.split_counts.values()) == 24

    # Determinism check
    for split_name in ("train", "val", "test"):
        assert [r.relative_path for r in splits_1[split_name]] == [
            r.relative_path for r in splits_2[split_name]
        ]
    assert manifest_1.multi_member_group_definitions == manifest_2.multi_member_group_definitions

    # Verify both exact and near-duplicate pairs stayed together
    split_of = {
        rec.relative_path: sname for sname, recs in splits_1.items() for rec in recs
    }
    assert split_of["Bicycle/2015_00001.jpg"] == split_of["Boat/2015_00007.jpg"]
    assert split_of["Bottle/2015_00013.jpg"] == split_of["Bus/2015_00019.jpg"]

    # Negative check: verify_zero_group_leakage rejects cross-split shared group IDs
    bad_group_map = {r.relative_path: r.relative_path for r in discovery.records}
    train_sample = splits_1["train"][0].relative_path
    val_sample = splits_1["val"][0].relative_path
    bad_group_map[train_sample] = "forced_shared_group"
    bad_group_map[val_sample] = "forced_shared_group"
    with pytest.raises(ValueError, match="Duplicate-group leakage"):
        verify_zero_group_leakage(splits_1, bad_group_map)

    out_splits = tmp_path / "custom_splits"
    exported_manifest, paths, _ = export_duplicate_aware_splits(
        root,
        out_splits,
        manifest_path=tmp_path / "duplicate_aware_split_manifest.json",
        seed=42,
    )
    assert (tmp_path / "duplicate_aware_split_manifest.json").exists()
    split_keys: tuple[SplitName, ...] = ("train", "val", "test")
    for split_key in split_keys:
        assert paths[split_key].exists()
    assert len(exported_manifest.split_assignment_files) == 3


def test_coco_pretraining_overlap_audit_unavailable_and_partial_matches(tmp_path: Path) -> None:
    root = create_synthetic_exdark_dataset(
        tmp_path / "exdark_coco_ov",
        classes=EXDARK_CLASSES[:2],
        images_per_class=2,
        image_size=(128, 160),
        seed=17,
    )
    _write_textured_image(root / "Images" / "Bicycle" / "2015_00002.jpg", size=(128, 160), seed=88)
    discovery = discover_exdark_dataset(root)

    # Case 1: no local COCO corpus available -> never claim zero overlap
    unverified = audit_coco_pretraining_overlap(discovery.records, exdark_root=root, coco_dirs=())
    assert unverified.coco_corpus_available is False
    assert unverified.coco_images_scanned == 0
    assert unverified.audit_status == "incomplete_coco_corpus_unavailable"
    assert "cannot claim zero overlap" in unverified.overlap_conclusion.lower()
    assert len(unverified.limitations) >= 2
    assert len(unverified.evaluation_implications) >= 2

    # Case 2: partial local COCO directory containing 1 exact + 1 resized match + 1 unrelated image
    coco_dir = tmp_path / "mock_coco_val2017"
    coco_dir.mkdir()
    (coco_dir / "000000000001.jpg").write_bytes(
        (root / "Images" / "Bicycle" / "2015_00001.jpg").read_bytes()
    )
    img2 = cv2.imread(str(root / "Images" / "Bicycle" / "2015_00002.jpg"))
    assert img2 is not None
    ok, enc2 = cv2.imencode(
        ".jpg", cv2.resize(img2, (100, 80)), [int(cv2.IMWRITE_JPEG_QUALITY), 85]
    )
    assert ok
    (coco_dir / "000000000002.jpg").write_bytes(enc2.tobytes())
    _write_textured_image(coco_dir / "000000999999.jpg", size=(120, 120), seed=31415)

    partial = audit_coco_pretraining_overlap(
        discovery.records, exdark_root=root, coco_dirs=[coco_dir]
    )
    assert partial.coco_corpus_available is True
    assert partial.coco_images_scanned == 3
    assert partial.audit_status == "partial_local_coco_subset"
    assert partial.exact_match_count == 1
    assert partial.perceptual_match_count >= 1
    assert "partial" in partial.overlap_conclusion.lower()

    md_path = partial.save_markdown(tmp_path / "coco_overlap.md")
    assert "000000000001.jpg" in md_path.read_text(encoding="utf-8")


def test_empty_image_policy_loader_consistency_and_cli(tmp_path: Path) -> None:
    root = create_synthetic_exdark_dataset(
        tmp_path / "exdark_empty_policy",
        classes=EXDARK_CLASSES[:3],
        images_per_class=2,
        image_size=(128, 160),
        seed=9,
    )
    # Assign 2015_00001.jpg explicitly to official train with zero bounding boxes
    meta_file = root / "Groundtruth" / "imageclasslist.txt"
    lines = meta_file.read_text(encoding="utf-8").splitlines()
    meta_file.write_text(
        "\n".join(
            "2015_00001.jpg 1 1 1 1" if line.startswith("2015_00001.jpg ") else line
            for line in lines
        )
        + "\n",
        encoding="utf-8",
    )
    empty_ann = root / "Groundtruth" / "Bicycle" / "2015_00001.jpg.txt"
    empty_ann.write_text("% bbGt version=3\n", encoding="utf-8")

    discovery = discover_exdark_dataset(root)
    rec0 = next(r for r in discovery.records if r.relative_path == "Bicycle/2015_00001.jpg")
    assert rec0.official_split_name == "train"
    assert len(rec0.boxes) == 0

    official_out = tmp_path / "official_splits"
    exported_paths, summary = export_exdark_coco_splits(
        discovery.records, official_out, strategy="official", overwrite=True
    )
    train_coco = json.loads(exported_paths["train"].read_text(encoding="utf-8"))
    train_files = {img["file_name"] for img in train_coco["images"]}
    assert "Bicycle/2015_00001.jpg" in train_files
    assert summary.split_counts["train"] == len(train_files)

    # Default filter_empty_targets=False preserves the 0-box train image and yields empty targets
    ds_unfiltered = ExDarkDetectionDataset(
        root, split="train", split_strategy="official", filter_empty_targets=False
    )
    assert len(ds_unfiltered) == len(train_files)
    empty_idx = next(
        i for i in range(len(ds_unfiltered)) if ds_unfiltered[i][1]["boxes"].shape[0] == 0
    )
    _, empty_target = ds_unfiltered[empty_idx]
    assert empty_target["boxes"].shape == (0, 4)
    assert empty_target["labels"].dtype == torch.int64
    assert empty_target["labels"].shape == (0,)

    # Training loader configuration with filter_empty_targets=True excludes only the 0-box sample
    ds_filtered = ExDarkDetectionDataset(
        root, split="train", split_strategy="official", filter_empty_targets=True
    )
    assert len(ds_filtered) == len(train_files) - 1

    anomaly = build_exdark_anomaly_report(
        discovery,
        split_assignment={r.relative_path: r.official_split_name for r in discovery.records},
    )
    assert "filter_empty_targets=False" in BBOX_ANOMALY_POLICY
    assert "filter_empty_targets=False" in anomaly.to_markdown()

    # Run duplicate audit CLI and ensure existing official_splits files stay untouched
    before_train_bytes = exported_paths["train"].read_bytes()
    from experiments.exdark_duplicate_audit import main as dup_cli_main

    cli_out = tmp_path / "cli_dup_audit"
    res = dup_cli_main(["--exdark-root", str(root), "--output-dir", str(cli_out)])
    assert res["total_images"] == 6
    assert res["zero_box_images_count"] == 1
    assert exported_paths["train"].read_bytes() == before_train_bytes
    for fname in (
        "exact_duplicate_report.json",
        "exact_duplicate_report.md",
        "near_duplicate_report.json",
        "near_duplicate_report.md",
        "duplicate_aware_split_manifest.json",
        "coco_pretraining_overlap_report.json",
        "coco_pretraining_overlap_report.md",
        "exdark_anomaly_report.json",
        "exdark_anomaly_report.md",
    ):
        assert (cli_out / fname).exists()
