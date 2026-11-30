"""Tests for Track 2A COCO-pretrained zero-shot Faster R-CNN evaluator on ExDark."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import torch

from degradelab.core.base import EvaluationError
from degradelab.detection import BaseDetectorAdapter, ModelConfig
from degradelab.detection.exdark import (
    EXDARK_CLASSES,
    ExDarkZeroShotEvalConfig,
    build_coco_zeroshot_detector,
    create_synthetic_exdark_dataset,
    discover_exdark_dataset,
    evaluate_exdark_zeroshot,
    export_duplicate_aware_splits,
    export_exdark_coco_splits,
    load_zeroshot_config,
    project_coco_json_to_exdark_coco_space,
)
from degradelab.detection.exdark.mapping import COCO_TOTAL_MODEL_CLASSES


class _StubCoco91Detector(BaseDetectorAdapter):
    """Deterministic 91-slot detector stub emitting mapped + unmapped + empty predictions."""

    def __init__(self, *, predict_for_first_n: int = 2) -> None:
        self._predict_for_first_n = predict_for_first_n
        self._seen = 0
        self._device = torch.device("cpu")
        self._module = torch.nn.Identity()

    @property
    def model_name(self) -> str:
        return "stub_coco91_fasterrcnn"

    @property
    def num_classes(self) -> int:
        return COCO_TOTAL_MODEL_CLASSES

    @property
    def device(self) -> Any:
        return self._device

    @property
    def module(self) -> Any:
        return self._module

    def forward_losses(
        self,
        images: Sequence[Any],
        targets: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def predict(self, images: Sequence[Any]) -> list[dict[str, Any]]:
        outputs: list[dict[str, Any]] = []
        for _ in images:
            idx = self._seen
            self._seen += 1
            if idx < self._predict_for_first_n:
                outputs.append(
                    {
                        # Include valid COCO 'bicycle' (2), ambiguous 'cup' (47),
                        # and unmapped COCO 'traffic light' (10)
                        "boxes": torch.tensor(
                            [
                                [16.0, 16.0, 72.0, 72.0],
                                [20.0, 20.0, 60.0, 60.0],
                                [5.0, 5.0, 30.0, 30.0],
                            ],
                            dtype=torch.float32,
                        ),
                        "scores": torch.tensor([0.92, 0.88, 0.95], dtype=torch.float32),
                        "labels": torch.tensor([2, 47, 10], dtype=torch.int64),
                    }
                )
            else:
                outputs.append(
                    {
                        "boxes": torch.zeros((0, 4), dtype=torch.float32),
                        "scores": torch.zeros((0,), dtype=torch.float32),
                        "labels": torch.zeros((0,), dtype=torch.int64),
                    }
                )
        return outputs


def test_build_coco_zeroshot_detector_preserves_91_slot_head() -> None:
    cfg = ModelConfig(
        architecture="fasterrcnn_resnet50_fpn_v2",
        pretrained=False,
        pretrained_backbone=False,
        num_classes=91,
        preserve_coco_head_if_compatible=True,
    )
    detector, provenance = build_coco_zeroshot_detector(cfg, device="cpu")
    assert detector.num_classes == 91
    out_features = int(detector.module.roi_heads.box_predictor.cls_score.out_features)
    assert out_features == 91
    assert provenance.coco_head_preserved is True
    assert provenance.classifier_out_features == 91
    assert provenance.head_replaced is False

    # Config rejects non-91 num_classes
    with pytest.raises(ValueError, match="91-slot COCO"):
        ExDarkZeroShotEvalConfig(
            model=ModelConfig(
                pretrained=False,
                pretrained_backbone=False,
                num_classes=13,
                preserve_coco_head_if_compatible=False,
            )
        )


def test_project_coco_json_12_vs_strict_10_and_raw_oob(tmp_path: Path) -> None:
    root = create_synthetic_exdark_dataset(
        tmp_path / "exdark_proj",
        classes=(
            EXDARK_CLASSES[0],  # Bicycle (1)
            EXDARK_CLASSES[6],  # Chair (7)
            EXDARK_CLASSES[7],  # Cup (8, ambiguous)
            EXDARK_CLASSES[11],  # Table (12, ambiguous)
        ),
        images_per_class=2,
        image_size=(120, 160),
        seed=5,
        include_edge_cases=True,
    )
    discovery = discover_exdark_dataset(root)
    split_dir = tmp_path / "splits"
    exported, _ = export_exdark_coco_splits(
        discovery.records, split_dir, strategy="official", overwrite=True
    )
    val_raw = json.loads(exported["val"].read_text(encoding="utf-8"))
    val_ids = [int(im["id"]) for im in val_raw["images"]]
    assert val_ids

    # 12-class clipped projection
    gt_12, map_12, audit_12, _ = project_coco_json_to_exdark_coco_space(
        val_raw,
        selected_image_ids=val_ids,
        exclude_ambiguous=False,
        annotation_geometry="clipped",
    )
    assert len(map_12.cat_id_to_label) == 12
    assert audit_12.gt_and_prediction_ids_match is True
    assert audit_12.excluded_ambiguous_classes == []
    assert gt_12["categories"]

    # Strict 10-class excludes Cup (47) and Table (67) from BOTH categories and GT
    gt_10, map_10, audit_10, _ = project_coco_json_to_exdark_coco_space(
        val_raw,
        selected_image_ids=val_ids,
        exclude_ambiguous=True,
        annotation_geometry="clipped",
    )
    assert len(map_10.cat_id_to_label) == 10
    assert 47 not in {int(a["category_id"]) for a in gt_10["annotations"]}
    assert 67 not in {int(a["category_id"]) for a in gt_10["annotations"]}
    assert audit_10.excluded_ambiguous_classes == ["Cup", "Table"]

    # Raw sensitivity check without exdark records raises explicit error
    with pytest.raises(EvaluationError, match="raw ExDark bbGt"):
        project_coco_json_to_exdark_coco_space(
            val_raw,
            selected_image_ids=val_ids,
            exclude_ambiguous=False,
            annotation_geometry="raw",
        )

    # Raw sensitivity check with raw records retains unclipped OOB count
    raw_by_path = {r.relative_path: r for r in discovery.records}
    all_raw = json.loads(exported["train"].read_text(encoding="utf-8"))
    combined = {
        **all_raw,
        "images": val_raw["images"] + all_raw["images"],
        "annotations": val_raw["annotations"] + all_raw["annotations"],
    }
    all_ids = [int(im["id"]) for im in combined["images"]]
    _, _, _, raw_oob_cnt = project_coco_json_to_exdark_coco_space(
        combined,
        selected_image_ids=all_ids,
        exclude_ambiguous=False,
        annotation_geometry="raw",
        raw_records_by_relpath=raw_by_path,
    )
    assert raw_oob_cnt >= 1

    # Explicitly assert raw boxes retain OOB coordinates while clipped boxes clamp to bounds
    gt_clipped_all, _, _, _ = project_coco_json_to_exdark_coco_space(
        combined,
        selected_image_ids=all_ids,
        exclude_ambiguous=False,
        annotation_geometry="clipped",
    )
    gt_raw_all, _, _, _ = project_coco_json_to_exdark_coco_space(
        combined,
        selected_image_ids=all_ids,
        exclude_ambiguous=False,
        annotation_geometry="raw",
        raw_records_by_relpath=raw_by_path,
    )
    raw_exceeds_bounds = any(
        (b[0] < 0 or b[1] < 0 or b[0] + b[2] > 160.0 or b[1] + b[3] > 120.0)
        for b in (ann["bbox"] for ann in gt_raw_all["annotations"])
    )
    clipped_within_bounds = all(
        (b[0] >= 0 and b[1] >= 0 and b[0] + b[2] <= 160.0 and b[1] + b[3] <= 120.0)
        for b in (ann["bbox"] for ann in gt_clipped_all["annotations"])
    )
    assert raw_exceeds_bounds
    assert clipped_within_bounds


def test_zeroshot_edge_cases_empty_gt_absent_classes_and_zero_preds(tmp_path: Path) -> None:
    root = create_synthetic_exdark_dataset(
        tmp_path / "exdark_edge",
        classes=(EXDARK_CLASSES[0], EXDARK_CLASSES[1], EXDARK_CLASSES[7]),
        images_per_class=2,
        image_size=(120, 160),
        seed=13,
        include_edge_cases=True,
    )
    # Force one official test image to have 0 boxes
    meta_file = root / "Groundtruth" / "imageclasslist.txt"
    meta_lines = meta_file.read_text(encoding="utf-8").splitlines()
    updated = []
    for line in meta_lines:
        if line.startswith("2015_00001.jpg "):
            updated.append("2015_00001.jpg 1 1 1 3")
        elif line.startswith("2015_00003.jpg "):
            updated.append("2015_00003.jpg 2 5 2 3")
        elif line.startswith("2015_00005.jpg "):
            updated.append("2015_00005.jpg 8 8 1 3")
        else:
            updated.append(line)
    (root / "Groundtruth" / "imageclasslist.txt").write_text(
        "\n".join(updated) + "\n", encoding="utf-8"
    )
    (root / "Groundtruth" / "Bicycle" / "2015_00001.jpg.txt").write_text(
        "% bbGt version=3\n", encoding="utf-8"
    )

    discovery = discover_exdark_dataset(root)
    splits_dir = tmp_path / "official_splits"
    exported, _ = export_exdark_coco_splits(
        discovery.records, splits_dir, strategy="official", overwrite=True
    )
    out_dir = tmp_path / "zeroshot_out"
    cfg = ExDarkZeroShotEvalConfig(
        experiment_name="edge_case_zeroshot",
        split_source="official",
        split_name="test",
        images_dir=root / "Images",
        annotations_json=exported["test"],
        exdark_root=root,
        output_dir=out_dir,
        class_scope="both",
        annotation_geometry="both",
        model=ModelConfig(pretrained=False, pretrained_backbone=False, num_classes=91),
        device="cpu",
    )
    report = evaluate_exdark_zeroshot(
        cfg, detector_override=_StubCoco91Detector(predict_for_first_n=1)
    )

    assert report.evaluation_scope == "full_split"
    assert report.total_raw_predictions == 3
    assert report.total_mapped_12_predictions == 2
    assert report.filtered_unmapped_coco_predictions == 1
    assert len(report.runs) == 4  # (all_12, strict_10) x (clipped, raw)

    all12_clipped = next(r for r in report.runs if r.protocol_id == "official_test_all_12_clipped")
    strict10_clipped = next(
        r for r in report.runs if r.protocol_id == "official_test_strict_10_clipped"
    )
    assert all12_clipped.overall.images_with_zero_gt >= 1
    assert all12_clipped.overall.images_with_zero_predictions >= 1
    assert "cat" in all12_clipped.overall.absent_categories
    assert all12_clipped.per_class["Cat"].gt_present is False
    assert all12_clipped.per_class["Cat"].ap is None
    assert strict10_clipped.mapping_audit.excluded_gt_annotation_count >= 1
    assert strict10_clipped.overall.num_predictions <= all12_clipped.overall.num_predictions
    assert all12_clipped.by_lighting
    assert all12_clipped.by_environment

    # Reproducibility metadata & non-silent absent-category AP=None check
    assert report.started_at_utc <= report.finished_at_utc
    assert report.total_wall_seconds >= 0.0
    assert report.seed == 42
    assert "cuda_version" in report.environment
    assert "gpu_model" in report.environment
    assert all12_clipped.overall.per_class_ap_defined["cat"] is None
    assert all12_clipped.overall.defined_ap is not None
    md_report = (out_dir / "zeroshot_eval_report.md").read_text(encoding="utf-8")
    assert "n/a (0 GT)" in md_report
    assert "Benchmark Freeze" in md_report or "Phase 1 Freeze" in md_report

    # Check slice with 0 GT boxes reports defined_ap=None instead of 0.0
    zero_gt_lighting = [s for s in all12_clipped.by_lighting.values() if s.num_ground_truth == 0]
    assert zero_gt_lighting
    assert zero_gt_lighting[0].defined_ap is None
    assert zero_gt_lighting[0].defined_ap50 is None

    for fname in (
        "zeroshot_config.json",
        "zeroshot_eval_report.json",
        "zeroshot_eval_report.md",
        "predictions.jsonl",
    ):
        assert (out_dir / fname).exists()


def test_zeroshot_cli_smoke_subset_and_duplicate_aware_non_destructive(tmp_path: Path) -> None:
    root = create_synthetic_exdark_dataset(
        tmp_path / "exdark_cli",
        classes=EXDARK_CLASSES[:4],
        images_per_class=6,
        image_size=(120, 160),
        seed=29,
    )
    dup_dir = tmp_path / "dup_splits"
    _, paths, _ = export_duplicate_aware_splits(root, dup_dir, seed=42)
    before_bytes = paths["test"].read_bytes()

    from experiments.exdark_zeroshot_eval import main as zeroshot_cli_main

    cli_out = tmp_path / "cli_smoke"
    res = zeroshot_cli_main(
        [
            "--split-source",
            "duplicate_aware",
            "--split",
            "test",
            "--images-dir",
            str(root / "Images"),
            "--annotations-json",
            str(paths["test"]),
            "--exdark-root",
            str(root),
            "--max-images",
            "2",
            "--device",
            "cpu",
            "--no-pretrained",
            "--output-dir",
            str(cli_out),
        ]
    )
    assert res["evaluation_scope"] == "smoke_subset"
    assert res["evaluated_images"] == 2
    assert res["coco_head_preserved"] is True
    assert paths["test"].read_bytes() == before_bytes
    assert "SMOKE TEST SUBSET" in (cli_out / "zeroshot_eval_report.md").read_text(encoding="utf-8")


def test_phase2a_yaml_configs_load_cleanly() -> None:
    for rel in (
        "configs/exdark_zeroshot_smoke_cpu.yaml",
        "configs/exdark_zeroshot_official_eval.yaml",
        "configs/exdark_zeroshot_duplicate_aware_eval.yaml",
    ):
        cfg = load_zeroshot_config(rel)
        assert cfg.model.num_classes == 91
        assert cfg.model.preserve_coco_head_if_compatible is True


def test_track2b_resumable_checkpoint_rng_best_metric_and_eval_annotations(tmp_path: Path) -> None:
    from degradelab.detection import (
        DatasetConfig,
        DetectionExperimentConfig,
        OptimizerConfig,
        SchedulerConfig,
        TrainingConfig,
        TransformConfig,
        create_synthetic_coco_dataset,
        run_detection_baseline,
    )
    from experiments.detection_baseline import main as baseline_cli_main

    paths = create_synthetic_coco_dataset(
        tmp_path / "synth_resume",
        num_train_images=2,
        num_val_images=2,
        image_size=(128, 128),
        seed=42,
    )
    run_dir = tmp_path / "run_resume"
    cfg = DetectionExperimentConfig(
        experiment_name="resume_test",
        output_dir=run_dir,
        seed=42,
        deterministic=False,
        device="cpu",
        overwrite=True,
        dataset=DatasetConfig(
            train_images_dir=paths["train_images_dir"],
            train_annotations=paths["train_annotations"],
            val_images_dir=paths["val_images_dir"],
            val_annotations=paths["val_annotations"],
        ),
        transforms=TransformConfig(horizontal_flip_prob=0.5),
        model=ModelConfig(
            architecture="fasterrcnn_resnet50_fpn_v2",
            pretrained=False,
            pretrained_backbone=False,
            min_size=128,
            max_size=160,
        ),
        optimizer=OptimizerConfig(name="sgd", lr=0.005, momentum=0.9, weight_decay=0.0005),
        scheduler=SchedulerConfig(name="step_lr", step_size=1, gamma=0.5),
        training=TrainingConfig(epochs=1, batch_size=2, eval_batch_size=2, num_workers=0),
    )
    run_detection_baseline(cfg)

    last_ckpt = torch.load(
        run_dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=False
    )
    assert last_ckpt["epoch"] == 0
    assert "rng_state" in last_ckpt
    assert last_ckpt["best_metric_value"] is not None

    # Resume to epoch 2 and ensure epoch 0 log line is preserved
    cfg_resume = cfg.model_copy(
        update={
            "training": cfg.training.model_copy(
                update={"epochs": 2, "resume_from": run_dir / "checkpoints" / "last.pt"}
            )
        }
    )
    resumed_summary = run_detection_baseline(cfg_resume)
    log_lines = (run_dir / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 2
    assert resumed_summary["final_val_metrics"] is not None

    # Evaluate best.pt against separate held-out split via --eval-annotations
    test_out = tmp_path / "test_eval_only"
    test_summary = baseline_cli_main(
        [
            "--config",
            str(run_dir / "resolved_config.yaml"),
            "--eval-only",
            "--checkpoint",
            str(run_dir / "checkpoints" / "best.pt"),
            "--eval-annotations",
            str(paths["val_annotations"]),
            "--output-dir",
            str(test_out),
            "--device",
            "cpu",
            "--no-pretrained",
        ]
    )
    assert (test_out / "baseline_summary.json").exists()
    assert test_summary["history"][0]["mode"] == "eval_only"


def test_load_checkpoint_uses_cpu_map_location_and_normalizes_rng_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from degradelab.detection.engine import _restore_rng_state, load_checkpoint

    class _FakeDetector:
        def __init__(self) -> None:
            self.device = torch.device("cuda:0")
            self.loaded: dict[str, Any] | None = None

        def load_state_dict(self, state_dict: dict[str, Any], *, strict: bool = True) -> None:
            del strict
            self.loaded = state_dict

    ckpt_path = tmp_path / "dummy_ckpt.pt"
    rng_tensor = torch.get_rng_state()
    torch.save(
        {
            "model_state_dict": {"weight": torch.tensor([1.0])},
            "rng_state": {
                "python": None,
                "numpy": None,
                "torch": rng_tensor.to(dtype=torch.int32),
                "cuda": None,
            },
        },
        ckpt_path,
    )

    seen_map_locations: list[Any] = []
    real_load = torch.load

    def _spy_load(path: Any, *, map_location: Any = None, weights_only: Any = False) -> Any:
        seen_map_locations.append(map_location)
        return real_load(path, map_location=map_location, weights_only=weights_only)

    monkeypatch.setattr(torch, "load", _spy_load)

    fake_detector = _FakeDetector()
    loaded = load_checkpoint(ckpt_path, detector=fake_detector)  # type: ignore[arg-type]
    assert seen_map_locations == ["cpu"]
    assert fake_detector.loaded is not None
    assert loaded["model_state_dict"]["weight"].item() == pytest.approx(1.0)

    _restore_rng_state(torch, {"torch": rng_tensor.to(dtype=torch.int32)})

