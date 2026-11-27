"""Tests for optional Matplotlib visualization and Phase 5 report charting."""

from __future__ import annotations

import builtins
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from degradelab import DegradationPipeline, EvaluationError, OptionalDependencyError
from degradelab.evaluation import (
    CallableClassificationAdapter,
    ClassificationExperimentConfig,
    EvaluationRunner,
    PreprocessingConfig,
)
from degradelab.utils.io import save_image
from degradelab.visualization import (
    plot_accuracy_vs_severity,
    plot_clean_vs_corrupted,
    plot_comparison,
    plot_confusion_matrix,
    plot_corruption_grid,
    plot_evaluation_summary,
    plot_per_corruption_comparison,
    plot_pipeline_steps,
    plot_profile,
    plot_severity_grid,
)


def _build_two_eval_reports(tmp_path: Path) -> tuple[Path, Path]:
    ds_dir = tmp_path / "val"
    for idx in range(3):
        save_image(
            np.full((24, 24, 3), 220 - idx * 5, dtype=np.uint8),
            ds_dir / "bright" / f"b{idx}.png",
        )
        save_image(
            np.full((24, 24, 3), 30 + idx * 5, dtype=np.uint8),
            ds_dir / "dark" / f"d{idx}.png",
        )

    def _model_a(batch: np.ndarray) -> np.ndarray:
        means = batch.mean(axis=(1, 2, 3))
        return np.stack([means - 0.5, 0.5 - means], axis=1).astype(np.float32)

    def _model_b(batch: np.ndarray) -> np.ndarray:
        means = batch.mean(axis=(1, 2, 3))
        return np.stack([means - 0.35, 0.35 - means], axis=1).astype(np.float32)

    paths: list[Path] = []
    for name, fn in (("model_a", _model_a), ("model_b", _model_b)):
        out_dir = tmp_path / f"eval_{name}"
        cfg = ClassificationExperimentConfig(
            experiment_name=f"exp_{name}",
            dataset_dir=ds_dir,
            output_dir=out_dir,
            seed=42,
            batch_size=4,
            device="cpu",
            preprocessing=PreprocessingConfig(target_size=(24, 24), channel_order="CHW"),
            corruptions=["low_light", "gaussian_noise"],
            severities=[1, 3, 5],
        )
        adapter = CallableClassificationAdapter(fn, num_classes=2, name=name)
        EvaluationRunner(cfg, adapter).run()
        paths.append(out_dir / "evaluation_report.json")
    return paths[0], paths[1]


def test_missing_matplotlib_raises_optional_dependency_error(
    monkeypatch: pytest.MonkeyPatch,
    rgb_uint8: np.ndarray,
) -> None:
    real_import = builtins.__import__

    def _block_mpl(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("Simulated missing matplotlib")
        return real_import(name, *args, **kwargs)

    for mod_name in list(sys.modules):
        if mod_name == "matplotlib" or mod_name.startswith("matplotlib."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_mpl)

    with pytest.raises(OptionalDependencyError, match='degradelab\\[viz\\]'):
        plot_comparison(rgb_uint8, rgb_uint8)


def test_image_pipeline_and_profile_visualizations(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
    gray_uint8: np.ndarray,
) -> None:
    pytest.importorskip("matplotlib")

    clean_copy = rgb_uint8.copy()
    degraded = DegradationPipeline([("low_light", 3)], seed=42).apply(rgb_uint8)

    comp_png = tmp_path / "comp.png"
    _fig1 = plot_comparison(rgb_uint8, degraded, output_path=comp_png)
    assert comp_png.exists() and comp_png.stat().st_size > 0
    # Source image must remain untouched
    np.testing.assert_array_equal(rgb_uint8, clean_copy)

    # Overwrite protection on saved figure
    with pytest.raises(FileExistsError):
        plot_comparison(rgb_uint8, degraded, output_path=comp_png, overwrite=False)

    # Grayscale & SVG export
    sev_svg = tmp_path / "sev_grid.svg"
    _fig2 = plot_severity_grid(
        gray_uint8,
        "gaussian_blur",
        severities=(1, 3, 5),
        output_path=sev_svg,
    )
    assert sev_svg.exists() and "<svg" in sev_svg.read_text(encoding="utf-8")

    grid_png = tmp_path / "corr_grid.png"
    _fig3 = plot_corruption_grid(
        rgb_uint8,
        ["gaussian_noise", "defocus_blur", "fog", "pixelation", "random_occlusion"],
        output_path=grid_png,
    )
    assert grid_png.exists()

    pipe = DegradationPipeline([("low_light", 2), ("sensor_noise", 2)], seed=10)
    pipe_png = tmp_path / "pipeline.png"
    _fig4 = plot_pipeline_steps(rgb_uint8, pipe, output_path=pipe_png)
    assert pipe_png.exists()

    prof_png = tmp_path / "profile.png"
    _fig5 = plot_profile(rgb_uint8, "nighttime_surveillance", output_path=prof_png)
    assert prof_png.exists()


def test_evaluation_report_visualizations_and_exports(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")

    report_a_path, report_b_path = _build_two_eval_reports(tmp_path)
    reports_map = {"Model A": report_a_path, "Model B": report_b_path}

    acc_png = tmp_path / "acc_sev.png"
    _fig1 = plot_accuracy_vs_severity(report_a_path, output_path=acc_png)
    assert acc_png.exists()

    multi_acc_svg = tmp_path / "multi_acc_sev.svg"
    _fig2 = plot_accuracy_vs_severity(reports_map, output_path=multi_acc_svg)
    assert multi_acc_svg.exists()

    per_corr_png = tmp_path / "per_corr.png"
    _fig3 = plot_per_corruption_comparison(
        reports_map,
        metric="absolute_accuracy_drop",
        output_path=per_corr_png,
    )
    assert per_corr_png.exists()

    clean_vs_png = tmp_path / "clean_vs_corr.png"
    _fig4 = plot_clean_vs_corrupted(reports_map, output_path=clean_vs_png)
    assert clean_vs_png.exists()

    cm_png = tmp_path / "cm.png"
    _fig5 = plot_confusion_matrix(
        report_a_path,
        condition_id="low_light_s5",
        normalize=True,
        output_path=cm_png,
    )
    assert cm_png.exists()

    summary_dir = tmp_path / "summary_charts"
    summary = plot_evaluation_summary(
        report_a_path,
        output_dir=summary_dir,
        formats=("png", "svg"),
    )
    assert len(summary.figures) == 4
    assert len(summary.saved_paths) == 8
    assert all(p.exists() for p in summary.saved_paths)

    with pytest.raises(EvaluationError, match="not found"):
        plot_confusion_matrix(report_a_path, condition_id="nonexistent_condition")
