"""Example 06: Generate image and evaluation report visualizations (requires degradelab[viz])."""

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
from degradelab.visualization import plot_evaluation_summary, plot_severity_grid


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        image = np.zeros((48, 48, 3), dtype=np.uint8)
        image[:, :, 0] = np.linspace(30, 230, 48, dtype=np.uint8)[None, :]
        image[12:36, 12:36] = [40, 200, 180]

        grid_path = root / "defocus_severity_grid.png"
        plot_severity_grid(image, "defocus_blur", seed=42, output_path=grid_path)

        ds_dir = root / "val"
        for idx in range(2):
            save_image(np.full((24, 24, 3), 220, dtype=np.uint8), ds_dir / "bright" / f"b{idx}.png")
            save_image(np.full((24, 24, 3), 30, dtype=np.uint8), ds_dir / "dark" / f"d{idx}.png")

        adapter = CallableClassificationAdapter(
            lambda b: np.stack([b.mean((1, 2, 3)) - 0.5, 0.5 - b.mean((1, 2, 3))], axis=1),
            num_classes=2,
            name="demo_model",
        )
        cfg = ClassificationExperimentConfig(
            dataset_dir=ds_dir,
            output_dir=root / "eval_out",
            preprocessing=PreprocessingConfig(target_size=(24, 24), channel_order="CHW"),
            corruptions=["low_light"],
            severities=[1, 3, 5],
        )
        report = EvaluationRunner(cfg, adapter).run()
        summary = plot_evaluation_summary(
            report,
            output_dir=root / "charts",
            formats=("png", "svg"),
        )
        print("Generated charts:", list(summary.figures.keys()))
        print("Saved files:", len(summary.saved_paths))


if __name__ == "__main__":
    main()
