"""Tests for modular evaluation runner, dataset alignment, and reporting."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from degradelab import DegradationPipeline, EvaluationError
from degradelab.datasets import process_dataset
from degradelab.evaluation import (
    CallableClassificationAdapter,
    ClassificationEvaluator,
    ClassificationExperimentConfig,
    EvaluationReport,
    EvaluationRunner,
    LabeledImageDataset,
    PreDegradedDatasetSpec,
    PreprocessingConfig,
    preprocess_image,
)
from degradelab.utils.io import save_image


def _make_class_dataset(root: Path, *, samples_per_class: int = 3) -> None:
    """Create a 2-class synthetic dataset where mean brightness encodes the class."""
    for idx in range(samples_per_class):
        # Class "bright" -> high pixel values (~220)
        bright = np.full((32, 32, 3), 220 - idx * 5, dtype=np.uint8)
        bright[8:24, 8:24] = [250, 230, 210]
        save_image(bright, root / "bright" / f"b_{idx}.png", overwrite=True)

        # Class "dark" -> low pixel values (~35)
        dark = np.full((32, 32, 3), 35 + idx * 5, dtype=np.uint8)
        dark[8:24, 8:24] = [20, 40, 50]
        save_image(dark, root / "dark" / f"d_{idx}.png", overwrite=True)


def _brightness_classifier_logits(batch: np.ndarray) -> np.ndarray:
    """Deterministic linear threshold classifier over preprocessed [0, 1] images.

    Class 0 = 'bright' (sorted alphabetically before 'dark'), Class 1 = 'dark'.
    Predicts 'bright' when per-image mean > 0.5 else 'dark'.
    """
    means = batch.mean(axis=(1, 2, 3))
    score_bright = means - 0.5
    score_dark = 0.5 - means
    return np.stack([score_bright, score_dark], axis=1).astype(np.float32)


def test_preprocessing_config_validation_and_modes(rgb_uint8: np.ndarray) -> None:
    cfg_chw = PreprocessingConfig(
        target_size=(24, 24),
        resize_mode="center_crop",
        color_mode="rgb",
        mean=(0.5, 0.5, 0.5),
        std=(0.25, 0.25, 0.25),
        channel_order="CHW",
    )
    out = preprocess_image(rgb_uint8, cfg_chw)
    assert out.shape == (3, 24, 24)
    assert out.dtype == np.float32

    cfg_gray = PreprocessingConfig(
        target_size=(16, 20),
        color_mode="grayscale",
        channel_order="HWC",
    )
    out_gray = preprocess_image(rgb_uint8, cfg_gray)
    assert out_gray.shape == (16, 20, 1)

    with pytest.raises(ValueError, match="strictly positive"):
        PreprocessingConfig(mean=(0.5,), std=(0.0,))
    with pytest.raises(ValueError, match="Specify both"):
        PreprocessingConfig(mean=(0.5,))


def test_labeled_dataset_validation_and_pre_degraded_alignment(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(EvaluationError, match="no supported images"):
        LabeledImageDataset(empty_dir)

    flat_dir = tmp_path / "flat"
    save_image(rgb_uint8, flat_dir / "no_class_folder.png")
    with pytest.raises(EvaluationError, match="class subdirectory"):
        LabeledImageDataset(flat_dir)

    clean_dir = tmp_path / "clean"
    _make_class_dataset(clean_dir, samples_per_class=2)
    ds = LabeledImageDataset(clean_dir)
    assert ds.class_names == ["bright", "dark"]
    assert len(ds) == 4

    # Missing image in pre-degraded dir fails explicitly
    deg_incomplete = tmp_path / "deg_incomplete"
    save_image(rgb_uint8, deg_incomplete / "bright/b_0.png")
    with pytest.raises(EvaluationError, match="missing 3 image"):
        ds.align_pre_degraded_directory(deg_incomplete)


def test_evaluation_runner_clean_vs_corrupted_and_exports(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean"
    _make_class_dataset(clean_dir, samples_per_class=3)

    # Pre-degrade a copy using Phase 4 dataset processor
    pre_deg_dir = tmp_path / "pre_degraded_low_light"
    process_dataset(
        clean_dir,
        pre_deg_dir,
        DegradationPipeline([("low_light", 5)], seed=42),
    )

    out_dir = tmp_path / "eval_out"
    config = ClassificationExperimentConfig(
        experiment_name="brightness_robustness_study",
        dataset_dir=clean_dir,
        output_dir=out_dir,
        seed=42,
        batch_size=4,
        device="cpu",
        preprocessing=PreprocessingConfig(target_size=(32, 32), channel_order="CHW"),
        corruptions=["low_light", "gaussian_noise"],
        severities=[1, 5],
        profiles=["nighttime_surveillance"],
        pre_degraded_datasets=[
            PreDegradedDatasetSpec(name="saved_low_light_s5", path=pre_deg_dir)
        ],
        save_predictions=True,
    )
    adapter = CallableClassificationAdapter(
        _brightness_classifier_logits,
        num_classes=2,
        name="brightness_threshold",
        device="cpu",
    )

    report = EvaluationRunner(config, adapter).run()

    assert report.status == "completed"
    assert report.benchmark_compatible is False
    assert report.clean_baseline.metrics is not None
    assert report.clean_baseline.metrics.accuracy == pytest.approx(1.0)

    by_id = {c.condition_id: c for c in report.conditions}
    # Strong low_light (s5) darkens "bright" images below 0.5 threshold -> accuracy drops
    assert by_id["low_light_s5"].metrics is not None
    assert by_id["low_light_s5"].metrics.accuracy < 1.0
    assert by_id["low_light_s5"].absolute_accuracy_drop is not None
    assert by_id["low_light_s5"].absolute_accuracy_drop > 0.0
    # Pre-degraded low_light_s5 directory should match online low_light_s5 accuracy
    assert by_id["pre_degraded:saved_low_light_s5"].metrics is not None
    assert by_id["pre_degraded:saved_low_light_s5"].metrics.accuracy == pytest.approx(
        by_id["low_light_s5"].metrics.accuracy
    )
    assert "profile:nighttime_surveillance" in by_id

    # Verify JSON & CSV artifacts exist and roundtrip cleanly
    json_path = out_dir / "evaluation_report.json"
    assert json_path.exists()
    reloaded = EvaluationReport.load_json(json_path)
    assert reloaded.experiment_name == "brightness_robustness_study"
    assert reloaded.aggregate_summary == report.aggregate_summary

    assert (out_dir / "conditions_summary.csv").exists()
    assert (out_dir / "per_corruption_summary.csv").exists()
    assert (out_dir / "per_severity_summary.csv").exists()
    assert (out_dir / "confusion_matrices.json").exists()
    assert (out_dir / "confusion_matrices" / "clean.csv").exists()

    with (out_dir / "conditions_summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 + len(report.conditions)

    # Overwrite protection when overwrite=False
    with pytest.raises(FileExistsError):
        EvaluationRunner(config, adapter).run()

    # Deterministic re-run with overwrite=True yields identical accuracy & predictions
    config_overwrite = config.model_copy(update={"overwrite": True})
    report_2 = EvaluationRunner(config_overwrite, adapter).run()
    assert report_2.predictions == report.predictions


def test_evaluation_failure_handling_and_bad_model_outputs(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean"
    _make_class_dataset(clean_dir, samples_per_class=2)
    ds = LabeledImageDataset(clean_dir)

    bad_shape_adapter = CallableClassificationAdapter(
        lambda b: np.zeros((b.shape[0], 5), dtype=np.float32),
        num_classes=5,
    )
    evaluator = ClassificationEvaluator(batch_size=2)
    with pytest.raises(EvaluationError, match="num_classes"):
        evaluator.evaluate(ds.samples, bad_shape_adapter, class_names=ds.class_names)

    nan_adapter = CallableClassificationAdapter(
        lambda b: np.full((b.shape[0], 2), np.nan, dtype=np.float32),
        num_classes=2,
    )
    with pytest.raises(EvaluationError, match="NaN or Inf"):
        evaluator.evaluate(ds.samples, nan_adapter, class_names=ds.class_names)

    # fail_fast=False records partial failure instead of silently reporting complete success
    cfg_partial = ClassificationExperimentConfig(
        dataset_dir=clean_dir,
        output_dir=tmp_path / "partial_out",
        corruptions=["low_light"],
        severities=[1],
        pre_degraded_datasets=[
            PreDegradedDatasetSpec(name="missing_dir", path=tmp_path / "does_not_exist")
        ],
        fail_fast=False,
    )
    ok_adapter = CallableClassificationAdapter(_brightness_classifier_logits, num_classes=2)
    partial_report = EvaluationRunner(cfg_partial, ok_adapter).run()
    assert partial_report.status == "partial_failure"
    assert partial_report.aggregate_summary.num_conditions_completed == 1
    assert partial_report.aggregate_summary.num_conditions_failed == 1
