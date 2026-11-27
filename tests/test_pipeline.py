"""Tests for DegradationPipeline composition, reproducibility, serialization, and errors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from degradelab import (
    BaseCorruption,
    CorruptionRegistry,
    CorruptionStepConfig,
    DegradationPipeline,
    InvalidImageError,
    InvalidParameterError,
    PipelineExecutionError,
    SeveritySpec,
    UnknownCorruptionError,
)
from degradelab.utils.metadata import load_metadata, save_metadata


def test_pipeline_deterministic_across_runs(rgb_uint8: np.ndarray) -> None:
    pipeline = DegradationPipeline(
        [
            ("low_light", 3),
            ("gaussian_noise", 2),
            ("motion_blur", 2),
            ("jpeg_compression", 3),
        ],
        seed=42,
        name="deterministic_test",
    )

    res1 = pipeline.apply_with_metadata(rgb_uint8, image_id="sample_01")
    res2 = pipeline.apply_with_metadata(rgb_uint8, image_id="sample_01")

    np.testing.assert_array_equal(res1.image, res2.image)
    assert res1.metadata.base_seed == 42
    assert res1.metadata.image_seed == res2.metadata.image_seed
    assert res1.metadata.pipeline_name == "deterministic_test"
    assert [t.corruption for t in res1.metadata.transformations] == [
        "low_light",
        "gaussian_noise",
        "motion_blur",
        "jpeg_compression",
    ]
    assert res1.metadata.execution_info["execution_mode"] == "sequential"
    assert res1.metadata.execution_info["num_steps_applied"] == 4


def test_pipeline_image_id_produces_independent_deterministic_streams(
    rgb_uint8: np.ndarray,
) -> None:
    pipeline = DegradationPipeline([("gaussian_noise", 3)], seed=42)

    a1 = pipeline.apply_with_metadata(rgb_uint8, image_id="img_a")
    a2 = pipeline.apply_with_metadata(rgb_uint8, image_id="img_a")
    b1 = pipeline.apply_with_metadata(rgb_uint8, image_id="img_b")

    np.testing.assert_array_equal(a1.image, a2.image)
    assert a1.metadata.image_seed != b1.metadata.image_seed
    assert not np.array_equal(a1.image, b1.image)


def test_pipeline_ordering_changes_output(rgb_uint8: np.ndarray) -> None:
    p_light_first = DegradationPipeline([("low_light", 4), ("gaussian_noise", 3)], seed=7)
    p_noise_first = DegradationPipeline([("gaussian_noise", 3), ("low_light", 4)], seed=7)

    out_a = p_light_first.apply(rgb_uint8)
    out_b = p_noise_first.apply(rgb_uint8)

    assert not np.array_equal(out_a, out_b)


def test_pipeline_compose_and_add_step(rgb_uint8: np.ndarray) -> None:
    p1 = DegradationPipeline([("low_light", 2)], seed=10, name="dim")
    p2 = DegradationPipeline([("gaussian_blur", 2)], seed=99, name="blur")
    composed = (p1 | p2).add_step("jpeg_compression", severity=2)

    assert len(composed) == 3
    assert composed.name == "dim+blur"
    assert composed.seed == 10
    res = composed.apply_with_metadata(rgb_uint8)
    assert [t.corruption for t in res.metadata.transformations] == [
        "low_light",
        "gaussian_blur",
        "jpeg_compression",
    ]


def test_pipeline_randomized_and_fixed_parameters(rgb_uint8: np.ndarray) -> None:
    pipeline = DegradationPipeline(
        [
            CorruptionStepConfig(
                corruption="gaussian_noise",
                severity=2,
                params={"std": {"distribution": "uniform", "low": 0.04, "high": 0.12}},
            ),
            CorruptionStepConfig(
                corruption="motion_blur",
                severity=2,
                params={
                    "kernel_size": {"distribution": "choice", "options": [5, 7, 9]},
                    "angle": {"distribution": "randint", "low": 15, "high": 45, "step": 15},
                },
            ),
        ],
        seed=123,
    )

    res_a1 = pipeline.apply_with_metadata(rgb_uint8, image_id="a")
    res_a2 = pipeline.apply_with_metadata(rgb_uint8, image_id="a")
    res_b = pipeline.apply_with_metadata(rgb_uint8, image_id="b")

    np.testing.assert_array_equal(res_a1.image, res_a2.image)
    assert res_a1.metadata.transformations == res_a2.metadata.transformations

    sampled_std = res_a1.metadata.transformations[0].params["std"]
    sampled_k = res_a1.metadata.transformations[1].params["kernel_size"]
    sampled_angle = res_a1.metadata.transformations[1].params["angle"]

    assert 0.04 <= sampled_std <= 0.12
    assert sampled_k in (5, 7, 9)
    assert sampled_angle in (15.0, 30.0, 45.0)
    assert res_a1.metadata.transformations[0].params != res_b.metadata.transformations[0].params


def test_pipeline_validates_random_parameter_bounds_early() -> None:
    with pytest.raises(InvalidParameterError):
        DegradationPipeline(
            [
                CorruptionStepConfig(
                    corruption="gaussian_noise",
                    severity=2,
                    params={"std": {"distribution": "uniform", "low": -0.5, "high": 0.1}},
                )
            ]
        )


def test_empty_pipeline_and_disabled_steps(
    rgb_uint8: np.ndarray,
    gray_uint8: np.ndarray,
    rgb_float32: np.ndarray,
) -> None:
    empty = DegradationPipeline([], seed=55)
    for arr in (rgb_uint8, gray_uint8, rgb_float32):
        res = empty.apply_with_metadata(arr)
        np.testing.assert_array_equal(res.image, arr)
        assert res.image is not arr
        assert res.metadata.transformations == []
        assert any("Empty pipeline" in note for note in res.metadata.notes)

    disabled_only = DegradationPipeline(
        [CorruptionStepConfig(corruption="gaussian_noise", severity=5, enabled=False)],
        seed=55,
    )
    res_disabled = disabled_only.apply_with_metadata(rgb_uint8)
    np.testing.assert_array_equal(res_disabled.image, rgb_uint8)
    assert res_disabled.metadata.execution_info["num_steps_configured"] == 1
    assert res_disabled.metadata.execution_info["num_steps_applied"] == 0


def test_pipeline_serialization_and_metadata_roundtrip(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
) -> None:
    pipeline = DegradationPipeline(
        [
            ("low_light", 3),
            CorruptionStepConfig(
                corruption="gaussian_noise",
                severity=2,
                params={"std": {"distribution": "uniform", "low": 0.03, "high": 0.06}},
            ),
        ],
        seed=77,
        name="custom_pipeline",
        description="Roundtrip test pipeline",
    )

    json_reloaded = DegradationPipeline.from_json(pipeline.to_json())
    yaml_reloaded = DegradationPipeline.from_yaml(pipeline.to_yaml())

    json_file = pipeline.save(tmp_path / "pipe.json")
    yaml_file = pipeline.save(tmp_path / "pipe.yaml")
    from_json_file = DegradationPipeline.load(json_file)
    from_yaml_file = DegradationPipeline.load(yaml_file)

    expected = pipeline.apply_with_metadata(rgb_uint8, image_id="roundtrip")
    for candidate in (json_reloaded, yaml_reloaded, from_json_file, from_yaml_file):
        actual = candidate.apply_with_metadata(rgb_uint8, image_id="roundtrip")
        np.testing.assert_array_equal(actual.image, expected.image)
        assert actual.metadata.transformations == expected.metadata.transformations

    meta_json = save_metadata(expected.metadata, tmp_path / "meta.json")
    meta_yaml = save_metadata(expected.metadata, tmp_path / "meta.yaml")
    assert load_metadata(meta_json) == expected.metadata
    assert load_metadata(meta_yaml) == expected.metadata


def test_pipeline_error_handling(gray_uint8: np.ndarray, rgb_uint8: np.ndarray) -> None:
    with pytest.raises(UnknownCorruptionError):
        DegradationPipeline([("does_not_exist", 3)])

    with pytest.raises(InvalidParameterError):
        DegradationPipeline([("gaussian_noise", 3)], profile="nighttime_surveillance")

    # Test isolated registry for runtime failure & channel incompatibility
    class _RgbOnlyCorruption(BaseCorruption):
        name = "rgb_only"
        category = "test"
        description = "RGB only test corruption."
        supports_grayscale = False

        def severity_schedule(self) -> dict[int, SeveritySpec]:
            return {
                lvl: SeveritySpec(level=lvl, params={}, calibration_note="x")
                for lvl in range(1, 6)
            }

        def _apply(
            self,
            image: np.ndarray,
            params: dict[str, Any],
            rng: np.random.Generator,
        ) -> np.ndarray:
            return image

    class _ExplodingCorruption(BaseCorruption):
        name = "exploding"
        category = "test"
        description = "Raises RuntimeError during _apply."

        def severity_schedule(self) -> dict[int, SeveritySpec]:
            return {
                lvl: SeveritySpec(level=lvl, params={}, calibration_note="x")
                for lvl in range(1, 6)
            }

        def _apply(
            self,
            image: np.ndarray,
            params: dict[str, Any],
            rng: np.random.Generator,
        ) -> np.ndarray:
            raise RuntimeError("boom")

    local_reg = CorruptionRegistry()
    local_reg.register(_RgbOnlyCorruption)
    local_reg.register(_ExplodingCorruption)

    rgb_only_pipe = DegradationPipeline([("rgb_only", 1)], registry=local_reg)
    with pytest.raises(InvalidImageError, match="does not support grayscale"):
        rgb_only_pipe.apply(gray_uint8)

    exploding_pipe = DegradationPipeline([("exploding", 2)], registry=local_reg)
    with pytest.raises(PipelineExecutionError, match="Step 0 \\('exploding', severity=2\\)"):
        exploding_pipe.apply(rgb_uint8)


def test_pipeline_sequential_batch_processing(
    rgb_uint8: np.ndarray,
    gray_uint8: np.ndarray,
) -> None:
    pipeline = DegradationPipeline([("gaussian_noise", 3), ("jpeg_compression", 2)], seed=42)

    batch_a = pipeline.apply_batch([rgb_uint8, rgb_uint8, gray_uint8])
    batch_b = pipeline.apply_batch([rgb_uint8, rgb_uint8, gray_uint8])

    assert len(batch_a) == 3
    for res_a, res_b in zip(batch_a, batch_b, strict=True):
        np.testing.assert_array_equal(res_a.image, res_b.image)
        assert res_a.metadata.image_seed == res_b.metadata.image_seed

    # Identical first two input images must receive independent deterministic noise
    assert batch_a[0].metadata.image_seed != batch_a[1].metadata.image_seed
    assert not np.array_equal(batch_a[0].image, batch_a[1].image)
    assert batch_a[2].image.shape == gray_uint8.shape

    with pytest.raises(InvalidParameterError):
        pipeline.apply_batch([rgb_uint8, gray_uint8], image_ids=["only_one"])
