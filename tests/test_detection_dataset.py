"""Tests for COCO detection dataset loading, bounding-box transforms, and DegradeLab integration."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from degradelab import DegradationPipeline, InvalidParameterError, OptionalDependencyError
from degradelab.detection import (
    CocoDetectionDataset,
    PhotometricDegradationTransform,
    RandomHorizontalFlipDetection,
    ResizeDetection,
    ToTensorFloat32,
    assert_valid_boxes,
    build_default_transforms,
    create_synthetic_coco_dataset,
    detection_collate_fn,
    validate_and_sanitize_boxes,
)
from degradelab.detection.config import ModelConfig
from degradelab.detection.metrics import evaluate_coco_detections
from degradelab.detection.models import build_faster_rcnn_detector


def test_missing_detection_dependencies_raise_optional_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _block_pkg(blocked_prefix: str) -> Any:
        def _importer(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == blocked_prefix or name.startswith(f"{blocked_prefix}."):
                raise ImportError(f"Simulated missing {blocked_prefix}")
            return real_import(name, *args, **kwargs)

        return _importer

    for mod_name in list(sys.modules):
        if mod_name == "torchvision" or mod_name.startswith("torchvision."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_pkg("torchvision"))
    with pytest.raises(OptionalDependencyError, match=r"degradelab\[detection\]"):
        build_faster_rcnn_detector(
            ModelConfig(pretrained=False, pretrained_backbone=False),
            num_classes=3,
        )

    monkeypatch.undo()
    for mod_name in list(sys.modules):
        if mod_name == "pycocotools" or mod_name.startswith("pycocotools."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_pkg("pycocotools"))
    with pytest.raises(OptionalDependencyError, match=r"degradelab\[detection\]"):
        evaluate_coco_detections({"images": [], "annotations": [], "categories": []}, [])


def test_synthetic_coco_fixture_and_dataset_loader(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    paths = create_synthetic_coco_dataset(
        tmp_path / "synth",
        num_train_images=4,
        num_val_images=2,
        image_size=(128, 160),
        seed=123,
    )
    assert paths["train_annotations"].exists()
    assert paths["val_annotations"].exists()

    ds = CocoDetectionDataset(
        paths["train_images_dir"],
        paths["train_annotations"],
        transforms=build_default_transforms(train=False),
    )
    assert len(ds) == 4
    assert ds.num_classes == 3  # background + 2 shape classes
    assert ds.category_mapping.label_to_name == {1: "square", 2: "circle"}

    image_tensor, target = ds[0]
    assert tuple(image_tensor.shape) == (3, 128, 160)
    assert str(image_tensor.dtype) == "torch.float32"
    assert float(image_tensor.min()) >= 0.0
    assert float(image_tensor.max()) <= 1.0
    assert tuple(target["boxes"].shape) == (2, 4)
    assert tuple(target["labels"].shape) == (2,)
    assert_valid_boxes(target["boxes"], image_width=160, image_height=128)

    # Collate batch
    batch_imgs, batch_tgts = detection_collate_fn([ds[0], ds[1]])
    assert len(batch_imgs) == 2
    assert len(batch_tgts) == 2


def test_box_sanitization_and_geometric_transforms() -> None:
    pytest.importorskip("torch")
    raw_boxes = np.array(
        [
            [-10.0, 5.0, 50.0, 60.0],  # Partially out of bounds -> clipped
            [30.0, 20.0, 30.0, 40.0],  # Zero width -> filtered
            [10.0, 10.0, 5.0, 25.0],   # Inverted x -> filtered
        ],
        dtype=np.float32,
    )
    labels = np.array([1, 2, 1], dtype=np.int64)
    boxes, clean_labels, clean_area, _ = validate_and_sanitize_boxes(
        raw_boxes,
        image_width=100,
        image_height=80,
        labels=labels,
        area=np.array([1.0, 1.0, 1.0], dtype=np.float32),
    )
    assert boxes.shape == (1, 4)
    assert np.allclose(boxes[0], [0.0, 5.0, 50.0, 60.0])
    assert clean_labels is not None and clean_labels.tolist() == [1]
    assert clean_area is not None and clean_area[0] == pytest.approx(50.0 * 55.0)

    # Horizontal flip transform preserves box validity and reflects x coordinates
    img = np.zeros((80, 100, 3), dtype=np.uint8)
    img[10:30, 10:40] = [255, 0, 0]
    target: dict[str, Any] = {
        "boxes": np.array([[10.0, 10.0, 40.0, 30.0]], dtype=np.float32),
        "labels": np.array([1], dtype=np.int64),
        "area": np.array([600.0], dtype=np.float32),
        "iscrowd": np.array([0], dtype=np.int64),
        "image_id": 1,
    }
    flip = RandomHorizontalFlipDetection(prob=1.0, seed=7)
    flipped_img, flipped_tgt = flip(img, target)
    assert np.allclose(flipped_tgt["boxes"][0], [60.0, 10.0, 90.0, 30.0])
    assert int(flipped_img[15, 75, 0]) == 255
    assert_valid_boxes(flipped_tgt["boxes"], image_width=100, image_height=80)

    # Resize transform scales boxes accurately
    resize = ResizeDetection((160, 200))
    resized_img, resized_tgt = resize(img, target)
    assert resized_img.shape == (160, 200, 3)
    assert np.allclose(resized_tgt["boxes"][0], [20.0, 20.0, 80.0, 60.0])
    assert resized_tgt["area"][0] == pytest.approx(2400.0)
    assert_valid_boxes(resized_tgt["boxes"], image_width=200, image_height=160)

    # Tensor conversion validates boxes
    tensor_img, tensor_tgt = ToTensorFloat32()(resized_img, resized_tgt)
    assert tuple(tensor_img.shape) == (3, 160, 200)
    assert tuple(tensor_tgt["boxes"].shape) == (1, 4)


def test_photometric_degradation_integration_and_geometric_guard(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    paths = create_synthetic_coco_dataset(
        tmp_path / "deg_synth",
        num_train_images=2,
        num_val_images=2,
        image_size=(96, 96),
        seed=42,
    )

    # Photometric corruption succeeds and preserves exact bounding boxes
    photometric = DegradationPipeline([("low_light", 3), ("gaussian_noise", 2)], seed=42)
    clean_ds = CocoDetectionDataset(paths["val_images_dir"], paths["val_annotations"])
    deg_ds = CocoDetectionDataset(
        paths["val_images_dir"],
        paths["val_annotations"],
        degradation_pipeline=photometric,
        degradation_seed=42,
    )
    clean_img, clean_tgt = clean_ds[0]
    deg_img, deg_tgt = deg_ds[0]
    assert clean_img.shape == deg_img.shape
    assert not np.allclose(clean_img.numpy(), deg_img.numpy())
    assert np.allclose(clean_tgt["boxes"].numpy(), deg_tgt["boxes"].numpy())

    # Spatial/geometric corruptions are explicitly rejected unless validated
    for bad_name in ("affine_transform", "perspective_transform", "elastic_transform", "zoom_blur"):
        bad_pipe = DegradationPipeline([(bad_name, 2)], seed=42)
        with pytest.raises(InvalidParameterError):
            PhotometricDegradationTransform(bad_pipe)

    # Dimension-changing resolution_downscale is also blocked
    bad_res = DegradationPipeline(
        [
            {
                "corruption": "resolution_downscale",
                "severity": 2,
                "params": {"preserve_dimensions": False},
            }
        ],
        seed=42,
    )
    with pytest.raises(InvalidParameterError):
        PhotometricDegradationTransform(bad_res)

    # Crowd / degenerate boxes are filtered cleanly on load
    raw_ann = json.loads(paths["val_annotations"].read_text(encoding="utf-8"))
    raw_ann["annotations"].append(
        {
            "id": 999,
            "image_id": raw_ann["images"][0]["id"],
            "category_id": 1,
            "bbox": [10.0, 10.0, 0.0, 20.0],
            "area": 0.0,
            "iscrowd": 0,
        }
    )
    bad_ann_path = tmp_path / "deg_synth" / "val" / "annotations_extra.json"
    bad_ann_path.write_text(json.dumps(raw_ann), encoding="utf-8")
    filtered_ds = CocoDetectionDataset(paths["val_images_dir"], bad_ann_path)
    _, tgt = filtered_ds[0]
    assert len(tgt["boxes"]) == 2
