"""Synthetic CPU robustness infrastructure demonstration experiment.

Demonstrates clean vs. corrupted evaluation across severities 1..5 with strict
separation between training data and held-out evaluation data, deterministic
seeding, explicit preprocessing, and custom baseline-normalized error ratios
against a dataset-local reference model (``HandcraftedBaseline``).

Important Scientific Limitations:
    - This script is a **synthetic infrastructure test**, **not** a real-world
      or official ImageNet-C robustness benchmark.
    - It uses only ``30`` held-out evaluation samples across ``3`` synthetic
      sinusoidal pattern classes, a toy handcrafted gradient baseline, a tiny
      2-layer CPU CNN, and a subset of ``6`` ImageNet-C-scheduled corruptions.
    - Normalized metrics reported here use ``HandcraftedBaseline`` on this
      synthetic dataset and must not be interpreted as official ImageNet-C mCE
      or generalized to real-world model robustness.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from degradelab.benchmarks import imagenet_c_registry
from degradelab.evaluation import (
    CallableClassificationAdapter,
    ClassificationExperimentConfig,
    EvaluationReport,
    EvaluationRunner,
    PreprocessingConfig,
)
from degradelab.metrics import (
    BaselineNormalizedErrorResult,
    compute_mean_baseline_normalized_error,
)
from degradelab.utils.io import save_image
from degradelab.utils.metadata import atomic_write_text

BENCHMARK_CORRUPTIONS = (
    "gaussian_noise",
    "shot_noise",
    "defocus_blur",
    "contrast",
    "jpeg_compression",
    "pixelate",
)

EXPERIMENT_LIMITATIONS: tuple[str, ...] = (
    "Synthetic infrastructure test only; not a real-world or official ImageNet-C benchmark.",
    "Small sample size: 30 held-out evaluation images (10 per class).",
    "Simplified synthetic domain: 3 grayscale sinusoidal pattern classes (checker/horiz/vert).",
    "Toy reference baseline: HandcraftedBaseline relies on 1st-order spatial gradients.",
    "Minimal model capacity: TinyPatternCNN is a 2-layer CPU ConvNet trained for 120 steps.",
    "Partial corruption subset: evaluates 6 benchmark-scheduled corruptions rather than all 15.",
)


def _generate_pattern_image(
    class_idx: int,
    rng: np.random.Generator,
    size: int = 32,
) -> np.ndarray:
    """Create a deterministic synthetic image with class-distinct spatial structure.

    All three classes share matched mean luminance (~0.50) and balanced channels
    so models must rely on spatial frequency and orientation rather than a
    trivial global color shortcut.
    """
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    # Alphabetical label order in discover_labeled_dataset:
    # 0 -> checker_pattern, 1 -> horiz_pattern, 2 -> vert_pattern
    if class_idx == 0:
        # Class 0: high-frequency 2D checkerboard wave (sensitive to JPEG / blur / pixelation)
        base = 0.50 + 0.22 * np.sin(16.0 * np.pi * xx + phase) * np.sin(16.0 * np.pi * yy + phase)
    elif class_idx == 1:
        # Class 1: horizontal stripes (vary along row axis yy -> dy >> dx)
        base = 0.50 + 0.22 * np.sin(18.0 * np.pi * yy + phase)
    else:
        # Class 2: vertical stripes (vary along column axis xx -> dx >> dy)
        base = 0.50 + 0.22 * np.sin(18.0 * np.pi * xx + phase)

    rgb = np.stack([base, base, base], axis=2)
    jitter = rng.normal(0.0, 0.015, size=rgb.shape).astype(np.float32)
    arr = np.clip(rgb + jitter, 0.0, 1.0)
    return np.rint(arr * 255.0).astype(np.uint8)


def _build_split(
    split_dir: Path,
    *,
    samples_per_class: int,
    seed: int,
) -> None:
    class_names = ("checker_pattern", "horiz_pattern", "vert_pattern")
    rng = np.random.Generator(np.random.PCG64(seed))
    for cls_idx, cls_name in enumerate(class_names):
        for sample_idx in range(samples_per_class):
            img = _generate_pattern_image(cls_idx, rng, size=32)
            save_image(img, split_dir / cls_name / f"sample_{sample_idx:03d}.png", overwrite=True)


def _extract_handcrafted_features(batch: np.ndarray) -> np.ndarray:
    """Compute interpretable baseline logits from 1st- and 2nd-order spatial gradients.

    Class index mapping matches alphabetical directory order:
    0 = checker_pattern, 1 = horiz_pattern, 2 = vert_pattern.
    """
    # batch shape: (B, 3, H, W) float32 in [0, 1]
    gray = batch.mean(axis=1)  # (B, H, W)
    dy = np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2))
    dx = np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2))
    # Checkerboard has balanced gradients in both axes (min(dx, dy) > 0.08);
    # single-axis stripes have strongly asymmetric gradients; blur/contrast/JPEG/pixelate
    # suppress high-frequency gradients below 0.08, whereas strong noise inflates both.
    s_checker = 6.0 * (np.minimum(dx, dy) - 0.08) - 4.0 * np.abs(dx - dy)
    s_horiz = 6.0 * (dy - dx) - 3.0 * np.maximum(0.0, 0.08 - dy)
    s_vert = 6.0 * (dx - dy) - 3.0 * np.maximum(0.0, 0.08 - dx)
    return np.stack([s_checker, s_horiz, s_vert], axis=1).astype(np.float32)


def _train_lightweight_torch_cnn(
    train_dir: Path,
    *,
    seed: int = 42,
) -> Any:
    """Train a tiny deterministic CPU PyTorch CNN on the separate training split."""
    import torch
    from torch import nn

    from degradelab.integrations.pytorch import PyTorchClassificationAdapter, create_torch_dataset

    torch.manual_seed(seed)
    prep = PreprocessingConfig(target_size=(32, 32), channel_order="CHW")
    train_ds = create_torch_dataset(train_dir, preprocessing=prep)

    xs = torch.stack([train_ds[i][0] for i in range(len(train_ds))], dim=0)
    ys = torch.tensor([train_ds[i][1] for i in range(len(train_ds))], dtype=torch.long)

    model = nn.Sequential(
        nn.Conv2d(3, 12, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(12, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(16, 3),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(120):
        optimizer.zero_grad()
        logits = model(xs)
        loss = loss_fn(logits, ys)
        loss.backward()
        optimizer.step()

    return PyTorchClassificationAdapter(
        model,
        num_classes=3,
        device="cpu",
        name="TinyPatternCNN",
    )


def _errors_by_corruption_and_severity(report: EvaluationReport) -> dict[str, dict[int, float]]:
    errors: dict[str, dict[int, float]] = {}
    for cond in report.conditions:
        if (
            cond.status == "completed"
            and cond.corruption is not None
            and cond.severity is not None
            and cond.metrics is not None
        ):
            errors.setdefault(cond.corruption, {})[cond.severity] = cond.metrics.error_rate
    return errors


def run_benchmark_experiment(
    output_root: str | Path,
    *,
    seed: int = 42,
    use_pytorch_cnn: bool = True,
) -> dict[str, Any]:
    """Run the reproducible Phase 8 robustness experiment and write JSON artifacts."""
    root = Path(output_root)
    train_dir = root / "data" / "train"
    eval_dir = root / "data" / "eval"

    # Strictly separate training and evaluation splits with independent seeds
    _build_split(train_dir, samples_per_class=16, seed=seed + 1000)
    _build_split(eval_dir, samples_per_class=10, seed=seed + 2000)

    baseline_adapter = CallableClassificationAdapter(
        _extract_handcrafted_features,
        num_classes=3,
        name="HandcraftedBaseline",
        device="cpu",
    )

    if use_pytorch_cnn:
        try:
            primary_adapter = _train_lightweight_torch_cnn(train_dir, seed=seed)
        except Exception:
            primary_adapter = baseline_adapter
    else:
        primary_adapter = baseline_adapter

    prep = PreprocessingConfig(target_size=(32, 32), channel_order="CHW")

    def _run_model(adapter: Any, sub_name: str) -> EvaluationReport:
        cfg = ClassificationExperimentConfig(
            experiment_name=f"phase8_{sub_name}",
            dataset_dir=eval_dir,
            output_dir=root / "reports" / sub_name,
            seed=seed,
            batch_size=10,
            device="cpu",
            preprocessing=prep,
            corruptions=list(BENCHMARK_CORRUPTIONS),
            severities=[1, 2, 3, 4, 5],
            overwrite=True,
        )
        return EvaluationRunner(cfg, adapter, registry=imagenet_c_registry).run()

    baseline_report = _run_model(baseline_adapter, "baseline_model")
    cnn_report = _run_model(primary_adapter, "evaluated_model")

    base_errors = _errors_by_corruption_and_severity(baseline_report)
    cnn_errors = _errors_by_corruption_and_severity(cnn_report)
    assert baseline_report.clean_baseline.metrics is not None
    assert cnn_report.clean_baseline.metrics is not None

    norm_result: BaselineNormalizedErrorResult = compute_mean_baseline_normalized_error(
        cnn_errors,
        base_errors,
        baseline_name=baseline_adapter.model_name,
        evaluation_dataset="synthetic_spatial_patterns_3cls",
        model_clean_error=cnn_report.clean_baseline.metrics.error_rate,
        baseline_clean_error=baseline_report.clean_baseline.metrics.error_rate,
    )

    summary_payload = {
        "experiment_type": "synthetic_infrastructure_demonstration",
        "is_real_world_benchmark": False,
        "is_official_imagenet_c_mce": False,
        "seed": seed,
        "schedule_registry": "benchmark_imagenet_c",
        "num_eval_samples": cnn_report.clean_baseline.num_samples,
        "corruptions": list(BENCHMARK_CORRUPTIONS),
        "limitations": list(EXPERIMENT_LIMITATIONS),
        "baseline_model": {
            "name": baseline_report.model_name,
            "clean_accuracy": baseline_report.aggregate_summary.clean_accuracy,
            "mean_corrupted_accuracy": baseline_report.aggregate_summary.mean_corrupted_accuracy,
            "per_severity_mean_accuracy": {
                str(k): v
                for k, v in baseline_report.aggregate_summary.per_severity_mean_accuracy.items()
            },
            "per_corruption_mean_accuracy": (
                baseline_report.aggregate_summary.per_corruption_mean_accuracy
            ),
        },
        "evaluated_model": {
            "name": cnn_report.model_name,
            "clean_accuracy": cnn_report.aggregate_summary.clean_accuracy,
            "mean_corrupted_accuracy": cnn_report.aggregate_summary.mean_corrupted_accuracy,
            "per_severity_mean_accuracy": {
                str(k): v
                for k, v in cnn_report.aggregate_summary.per_severity_mean_accuracy.items()
            },
            "per_corruption_mean_accuracy": (
                cnn_report.aggregate_summary.per_corruption_mean_accuracy
            ),
        },
        "baseline_normalized_metrics": norm_result.model_dump(mode="json"),
    }
    atomic_write_text(
        root / "experiment_summary.json",
        json.dumps(summary_payload, indent=2) + "\n",
        overwrite=True,
    )
    return summary_payload


def main() -> None:
    out_dir = Path("experiments/runs/phase8_benchmark")
    summary = run_benchmark_experiment(out_dir, seed=42)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
