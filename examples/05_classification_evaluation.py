"""Example 05: Evaluate a classification model across clean and degraded severities."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from degradelab.evaluation import (
    CallableClassificationAdapter,
    ClassificationExperimentConfig,
    EvaluationRunner,
    PreprocessingConfig,
)
from degradelab.utils.io import save_image


def _threshold_classifier(batch: np.ndarray) -> np.ndarray:
    means = batch.mean(axis=(1, 2, 3))
    return np.stack([means - 0.5, 0.5 - means], axis=1).astype(np.float32)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ds_dir = root / "val"
        out_dir = root / "reports"

        for idx in range(3):
            save_image(np.full((32, 32, 3), 220, dtype=np.uint8), ds_dir / "bright" / f"b{idx}.png")
            save_image(np.full((32, 32, 3), 30, dtype=np.uint8), ds_dir / "dark" / f"d{idx}.png")

        adapter = CallableClassificationAdapter(
            _threshold_classifier,
            num_classes=2,
            name="brightness_threshold_demo",
        )
        cfg = ClassificationExperimentConfig(
            experiment_name="demo_robustness_eval",
            dataset_dir=ds_dir,
            output_dir=out_dir,
            seed=42,
            batch_size=4,
            preprocessing=PreprocessingConfig(target_size=(32, 32), channel_order="CHW"),
            corruptions=["low_light", "gaussian_noise"],
            severities=[1, 3, 5],
        )
        report = EvaluationRunner(cfg, adapter).run()
        print("Clean accuracy:", report.aggregate_summary.clean_accuracy)
        print("Mean corrupted accuracy:", report.aggregate_summary.mean_corrupted_accuracy)
        print("Exported JSON report:", (out_dir / "evaluation_report.json").exists())


if __name__ == "__main__":
    main()
