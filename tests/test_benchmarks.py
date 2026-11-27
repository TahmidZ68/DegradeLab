"""Phase 8 tests: benchmark compatibility, validation coverage, metrics, and experiment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from degradelab import EvaluationError, registry
from degradelab.benchmarks import (
    IMAGENET_C_ALEXNET_MEAN_ERRORS,
    IMAGENET_C_PRIMARY_CORRUPTIONS,
    IMAGENET_C_VALIDATION_CORRUPTIONS,
    build_controlled_test_images,
    cifar_c_registry,
    get_compatibility_matrix,
    get_validation_coverage_report,
    imagenet_c_registry,
    run_reference_validation_suite,
    run_stochastic_validation_suite,
)
from degradelab.metrics import (
    compute_baseline_normalized_corruption_error,
    compute_mean_baseline_normalized_error,
    compute_mean_corruption_error,
    compute_official_imagenet_c_mce,
)
from experiments.robustness_benchmark_experiment import run_benchmark_experiment


def test_compatibility_matrix_and_primary_vs_validation_splits() -> None:
    matrix = get_compatibility_matrix()
    audited_names = [entry.degradelab_corruption for entry in matrix]
    assert len(matrix) == len(registry) == 34
    assert sorted(audited_names) == sorted(registry.list_names())

    assert len(IMAGENET_C_PRIMARY_CORRUPTIONS) == 15
    assert IMAGENET_C_VALIDATION_CORRUPTIONS == (
        "speckle_noise",
        "gaussian_blur",
        "spatter",
        "saturate",
    )
    assert set(IMAGENET_C_ALEXNET_MEAN_ERRORS) == set(IMAGENET_C_PRIMARY_CORRUPTIONS)

    # Confirm imagenet_c_registry holds 9 primary + 1 validation (speckle_noise)
    reg_names = set(imagenet_c_registry.list_names())
    assert len(reg_names) == 10
    assert len(reg_names & set(IMAGENET_C_PRIMARY_CORRUPTIONS)) == 9
    assert reg_names & set(IMAGENET_C_VALIDATION_CORRUPTIONS) == {"speckle_noise"}

    speckle = imagenet_c_registry.get("speckle_noise")
    assert "validation" in speckle.description.lower()
    assert "not a primary 15-corruption test" in speckle.description.lower()


def test_benchmark_registries_preserve_contracts_and_determinism() -> None:
    images = build_controlled_test_images(size=48)
    for reg, expected_schedule in (
        (imagenet_c_registry, "benchmark_imagenet_c"),
        (cifar_c_registry, "benchmark_cifar_c"),
    ):
        for name in reg.list_names():
            corr = reg.get(name)
            assert corr.schedule_type == expected_schedule
            assert set(corr.severity_schedule().keys()) == {1, 2, 3, 4, 5}
            for img in images.values():
                out1 = corr.apply(img, severity=3, seed=42)
                out2 = corr.apply(img, severity=3, seed=42)
                assert out1.shape == img.shape
                assert out1.dtype == img.dtype
                np.testing.assert_array_equal(out1, out2)
                if img.ndim == 3 and img.shape[2] == 4:
                    np.testing.assert_array_equal(out1[:, :, 3], img[:, :, 3])


def test_deterministic_and_stochastic_validation_and_coverage_report() -> None:
    records = run_reference_validation_suite(severities=(1, 3, 5))
    bench_records = [r for r in records if r.schedule_source == "benchmark_imagenet_c"]
    cifar_records = [r for r in records if r.schedule_source == "benchmark_cifar_c"]
    native_records = [r for r in records if r.schedule_source == "degradelab"]

    # Exact validation covers ONLY 6 deterministic ImageNet-C entries + 1 CIFAR-C pixelate
    assert len(bench_records) == 6 * 5 * 3
    assert len(cifar_records) == 1 * 5 * 3
    for rec in bench_records + cifar_records:
        assert rec.diff.mae == pytest.approx(0.0, abs=1e-6)
        assert rec.diff.rmse == pytest.approx(0.0, abs=1e-6)
        assert rec.diff.max_abs_diff == pytest.approx(0.0, abs=1e-6)

    # Stochastic benchmark corruptions match theoretical empirical distributions at severity 1
    stoch = run_stochastic_validation_suite(severities=(1,), size=256, seed=42)
    assert len(stoch) == 5  # 4 ImageNet-C stochastic + 1 CIFAR-C gaussian_noise
    for srec in stoch:
        assert srec.abs_error < 0.005

    # Coverage report covers 10 ImageNet-C + 2 CIFAR-C + 34 DegradeLab-native = 46 entries
    coverage = get_validation_coverage_report()
    assert len(coverage) == 46
    exact_entries = [
        c
        for c in coverage
        if c.validation_coverage == "Exact numerical reference validation"
    ]
    assert len(exact_entries) == 7  # 6 ImageNet-C deterministic + 1 CIFAR-C pixelate

    # Native schedules diverge measurably on natural texture
    natural_native = [r for r in native_records if r.image_type == "natural_texture"]
    assert any(r.diff.mae > 0.01 for r in natural_native)


def test_custom_baseline_normalized_vs_official_imagenet_c_mce() -> None:
    # 1) Custom baseline normalization explicitly marks non-official status & baseline identity
    custom_errors = {
        "gaussian_noise": {1: 0.20, 2: 0.30, 3: 0.40, 4: 0.50, 5: 0.60},
        "contrast": {1: 0.15, 2: 0.25, 3: 0.35, 4: 0.45, 5: 0.55},
    }
    res = compute_mean_baseline_normalized_error(
        custom_errors,
        custom_errors,
        baseline_name="HandcraftedBaseline",
        evaluation_dataset="my_eval_split",
        model_clean_error=0.10,
        baseline_clean_error=0.10,
    )
    assert res.metric_scope == "custom_baseline"
    assert res.is_official_imagenet_c_mce is False
    assert res.baseline_name == "HandcraftedBaseline"
    assert res.evaluation_dataset == "my_eval_split"
    assert res.mean_baseline_normalized_error == pytest.approx(1.0)
    assert res.mean_baseline_relative_error == pytest.approx(1.0)

    # Legacy alias retains explicit non-official marker
    legacy = compute_mean_corruption_error(
        custom_errors,
        custom_errors,
        baseline_name="custom",
        model_clean_error=0.10,
        baseline_clean_error=0.10,
    )
    assert legacy.is_official_imagenet_c_mce is False
    assert legacy.mce == pytest.approx(1.0)

    # 2) Official ImageNet-C mCE requires primary protocol + uses AlexNet denominators
    all_15_half_alexnet = {
        name: {s: 0.5 * err for s in range(1, 6)}
        for name, err in IMAGENET_C_ALEXNET_MEAN_ERRORS.items()
    }
    official = compute_official_imagenet_c_mce(
        all_15_half_alexnet,
        model_clean_error=0.20,
    )
    assert official.is_official_imagenet_c_mce is True
    assert official.baseline_name == "ImageNet-C AlexNet"
    assert official.mce == pytest.approx(0.5)
    assert official.relative_mce is not None

    # Rejects validation-set corruptions (e.g., speckle_noise)
    with pytest.raises(EvaluationError, match="15 primary"):
        compute_official_imagenet_c_mce(
            {"speckle_noise": {s: 0.2 for s in range(1, 6)}},
            require_all_primary_corruptions=False,
        )

    # Rejects incomplete primary sets by default
    with pytest.raises(EvaluationError, match="requires all 15"):
        compute_official_imagenet_c_mce(custom_errors)

    # Missing severity and zero baseline errors fail loudly
    with pytest.raises(EvaluationError, match="missing severity"):
        compute_baseline_normalized_corruption_error(
            {1: 0.1, 2: 0.2},
            0.5,
            corruption_name="gaussian_noise",
        )
    with pytest.raises(EvaluationError, match="must be in"):
        compute_baseline_normalized_corruption_error(
            {s: 0.1 for s in range(1, 6)},
            0.0,
            corruption_name="x",
        )


def test_reproducible_synthetic_infrastructure_experiment(tmp_path: Path) -> None:
    run1_dir = tmp_path / "run1"
    run2_dir = tmp_path / "run2"

    res1 = run_benchmark_experiment(run1_dir, seed=42, use_pytorch_cnn=True)
    res2 = run_benchmark_experiment(run2_dir, seed=42, use_pytorch_cnn=True)

    assert res1 == res2
    assert res1["experiment_type"] == "synthetic_infrastructure_demonstration"
    assert res1["is_real_world_benchmark"] is False
    assert res1["is_official_imagenet_c_mce"] is False
    assert len(res1["limitations"]) >= 5
    assert res1["num_eval_samples"] == 30
    assert res1["baseline_model"]["clean_accuracy"] == pytest.approx(1.0)
    assert res1["evaluated_model"]["clean_accuracy"] >= 0.9

    norm = res1["baseline_normalized_metrics"]
    assert norm["metric_scope"] == "custom_baseline"
    assert norm["is_official_imagenet_c_mce"] is False
    assert norm["baseline_name"] == "HandcraftedBaseline"
    assert "baseline_normalized_corruption_error" in norm
    assert "baseline_relative_corruption_error" in norm

    assert (run1_dir / "experiment_summary.json").exists()
    reloaded = json.loads((run1_dir / "experiment_summary.json").read_text(encoding="utf-8"))
    assert reloaded == res1


def test_synthetic_experiment_cpu_baseline_fallback_without_torch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins
    import sys

    real_import = builtins.__import__

    def _block_torch(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch" or name.startswith("torch."):
            raise ImportError("Simulated missing torch for core CI fallback")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_torch)

    fallback_res = run_benchmark_experiment(tmp_path / "fallback", seed=42, use_pytorch_cnn=True)
    assert fallback_res["baseline_model"]["name"] == "HandcraftedBaseline"
    assert fallback_res["evaluated_model"]["name"] == "HandcraftedBaseline"
    norm = fallback_res["baseline_normalized_metrics"]
    assert norm["is_official_imagenet_c_mce"] is False
    assert norm["mean_baseline_normalized_error"] == pytest.approx(1.0)
