"""Tests for Faster R-CNN forward/backward, COCO eval, checkpoints, and CPU smoke runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from degradelab.detection import (
    CocoDetectionDataset,
    DatasetConfig,
    DetectionExperimentConfig,
    ModelConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
    TransformConfig,
    build_faster_rcnn_detector,
    create_synthetic_coco_dataset,
    detection_collate_fn,
    evaluate_coco_detections,
    load_checkpoint,
    run_detection_baseline,
    save_checkpoint,
    set_global_seed,
)


def test_faster_rcnn_forward_and_backward_cpu(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    set_global_seed(42, deterministic=False)
    paths = create_synthetic_coco_dataset(
        tmp_path / "fwd_bwd",
        num_train_images=2,
        num_val_images=2,
        image_size=(128, 128),
        seed=42,
    )
    ds = CocoDetectionDataset(paths["train_images_dir"], paths["train_annotations"])
    images, targets = detection_collate_fn([ds[0], ds[1]])

    detector = build_faster_rcnn_detector(
        ModelConfig(
            architecture="fasterrcnn_resnet50_fpn_v2",
            pretrained=False,
            pretrained_backbone=False,
            min_size=128,
            max_size=160,
        ),
        num_classes=ds.num_classes,
        device="cpu",
    )

    # Training forward + backward pass
    loss_dict = detector.forward_losses(images, targets)
    expected_keys = {"loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"}
    assert expected_keys.issubset(set(loss_dict.keys()))
    total_loss = sum(loss_dict.values())
    assert torch.isfinite(total_loss)
    total_loss.backward()

    has_grad = any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in detector.module.parameters()
        if p.requires_grad
    )
    assert has_grad

    # Evaluation forward pass
    preds = detector.predict(images)
    assert len(preds) == 2
    for pred in preds:
        assert {"boxes", "labels", "scores"}.issubset(set(pred.keys()))
        assert pred["boxes"].ndim == 2 and pred["boxes"].shape[1] == 4


def test_coco_evaluation_metrics_ap_ap50_ap75(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")
    paths = create_synthetic_coco_dataset(
        tmp_path / "coco_eval",
        num_train_images=2,
        num_val_images=3,
        image_size=(128, 128),
        seed=99,
    )
    gt_raw = json.loads(paths["val_annotations"].read_text(encoding="utf-8"))
    ds = CocoDetectionDataset(paths["val_images_dir"], paths["val_annotations"])

    # Exact predictions -> AP, AP50, AP75 should all equal 1.0
    perfect_preds: list[dict[str, Any]] = []
    for sample in ds.samples:
        boxes = []
        labels = []
        scores = []
        for ann in sample["annotations"]:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ds.category_mapping.cat_id_to_label[int(ann["category_id"])])
            scores.append(0.99)
        perfect_preds.append(
            {
                "image_id": sample["image_id"],
                "boxes": boxes,
                "labels": labels,
                "scores": scores,
            }
        )

    metrics = evaluate_coco_detections(
        gt_raw,
        perfect_preds,
        category_mapping=ds.category_mapping,
    )
    assert metrics.ap == pytest.approx(1.0, abs=1e-4)
    assert metrics.ap50 == pytest.approx(1.0, abs=1e-4)
    assert metrics.ap75 == pytest.approx(1.0, abs=1e-4)
    assert metrics.num_images == 3
    assert metrics.num_ground_truth == 6
    assert metrics.num_predictions == 6

    # Empty predictions -> 0.0 metrics without crashing
    empty_metrics = evaluate_coco_detections(gt_raw, [], category_mapping=ds.category_mapping)
    assert empty_metrics.ap == 0.0
    assert empty_metrics.ap50 == 0.0
    assert empty_metrics.ap75 == 0.0
    assert empty_metrics.num_predictions == 0


def test_checkpoint_save_load_and_end_to_end_cpu_smoke(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("pycocotools")

    data_root = tmp_path / "smoke_data"
    paths = create_synthetic_coco_dataset(
        data_root,
        num_train_images=2,
        num_val_images=2,
        image_size=(128, 128),
        seed=42,
    )
    out_dir = tmp_path / "smoke_run"

    cfg = DetectionExperimentConfig(
        experiment_name="test_cpu_smoke",
        output_dir=out_dir,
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
        transforms=TransformConfig(horizontal_flip_prob=0.5, allow_geometric_degradations=False),
        model=ModelConfig(
            architecture="fasterrcnn_resnet50_fpn",
            pretrained=False,
            pretrained_backbone=False,
            min_size=128,
            max_size=160,
        ),
        optimizer=OptimizerConfig(name="sgd", lr=0.005),
        scheduler=SchedulerConfig(name="step_lr", step_size=1, gamma=0.5),
        training=TrainingConfig(epochs=1, batch_size=2, eval_batch_size=2, num_workers=0),
    )

    summary = run_detection_baseline(cfg)
    assert summary["status"] == "completed"
    assert summary["is_research_finding"] is False
    assert (out_dir / "resolved_config.yaml").exists()
    assert (out_dir / "train_log.jsonl").exists()
    assert (out_dir / "baseline_summary.json").exists()
    assert (out_dir / "checkpoints" / "last.pt").exists()
    assert (out_dir / "checkpoints" / "best.pt").exists()

    val_metrics = summary["final_val_metrics"]
    assert 0.0 <= val_metrics["ap"] <= 1.0
    assert 0.0 <= val_metrics["ap50"] <= 1.0
    assert 0.0 <= val_metrics["ap75"] <= 1.0

    # Verify checkpoint reload produces identical predictions on deterministic input
    ds = CocoDetectionDataset(paths["val_images_dir"], paths["val_annotations"])
    img, _ = ds[0]

    reloaded_detector = build_faster_rcnn_detector(
        cfg.model,
        num_classes=ds.num_classes,
        device="cpu",
    )
    ckpt = load_checkpoint(out_dir / "checkpoints" / "last.pt", detector=reloaded_detector)
    assert ckpt["epoch"] == 0

    pred_a = reloaded_detector.predict([img])[0]

    extra_ckpt = tmp_path / "manual_save.pt"
    save_checkpoint(extra_ckpt, detector=reloaded_detector, epoch=1)
    fresh_detector = build_faster_rcnn_detector(cfg.model, num_classes=ds.num_classes, device="cpu")
    load_checkpoint(extra_ckpt, detector=fresh_detector)
    pred_b = fresh_detector.predict([img])[0]

    assert torch.allclose(pred_a["boxes"], pred_b["boxes"])
    assert torch.allclose(pred_a["scores"], pred_b["scores"])
    assert torch.equal(pred_a["labels"], pred_b["labels"])

    # Verify eval-only mode from saved checkpoint
    eval_summary = run_detection_baseline(
        cfg,
        eval_only=True,
        checkpoint_path=out_dir / "checkpoints" / "last.pt",
    )
    assert eval_summary["final_val_metrics"]["ap"] == pytest.approx(val_metrics["ap"])
