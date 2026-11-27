"""Tests for YAML degradation profiles, presets, and validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from degradelab import DegradationPipeline, ProfileValidationError, list_profiles, load_profile
from degradelab.profiles import save_profile, validate_profile

EXPECTED_PROFILES = [
    "foggy_environment",
    "industrial_inspection",
    "low_light_mobile",
    "low_resolution_cctv",
    "motion_blurred_camera",
    "nighttime_surveillance",
    "rainy_outdoor",
]


def test_all_seven_builtin_profiles_exist_and_validate() -> None:
    available = list_profiles()
    assert available == EXPECTED_PROFILES

    for name in EXPECTED_PROFILES:
        profile = load_profile(name)
        assert profile.name == name
        assert profile.is_approximation is True
        assert "not a physically validated" in profile.disclaimer.lower()
        assert len(profile.description.strip()) > 10
        assert len(profile.use_case.strip()) > 10
        assert len(profile.pipeline) >= 3


@pytest.mark.parametrize("name", EXPECTED_PROFILES)
def test_builtin_profiles_execute_deterministically(
    name: str,
    rgb_uint8: np.ndarray,
    gray_uint8: np.ndarray,
) -> None:
    pipeline = DegradationPipeline(profile=name, seed=101)

    res1 = pipeline.apply_with_metadata(rgb_uint8, image_id="frame_01")
    res2 = pipeline.apply_with_metadata(rgb_uint8, image_id="frame_01")
    np.testing.assert_array_equal(res1.image, res2.image)
    assert res1.image.shape == rgb_uint8.shape
    assert res1.image.dtype == np.uint8
    assert res1.metadata.pipeline_name == name
    assert any("approximation" in note.lower() for note in res1.metadata.notes)

    out_gray = pipeline.apply(gray_uint8, image_id="frame_01")
    assert out_gray.shape == gray_uint8.shape
    assert out_gray.dtype == np.uint8


def test_custom_profile_yaml_save_and_load_roundtrip(tmp_path: Path) -> None:
    profile = load_profile("nighttime_surveillance")
    yaml_path = save_profile(profile, tmp_path / "custom_night.yaml")
    reloaded = load_profile(yaml_path)
    assert reloaded == profile


def test_invalid_profiles_raise_explicit_errors(tmp_path: Path) -> None:
    with pytest.raises(ProfileValidationError, match="Unknown profile"):
        load_profile("nonexistent_profile")

    with pytest.raises(FileNotFoundError):
        load_profile(tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "bad_syntax.yaml"
    bad_yaml.write_text("name: [unclosed", encoding="utf-8")
    with pytest.raises(ProfileValidationError, match="Failed to parse"):
        load_profile(bad_yaml)

    unknown_corr = tmp_path / "unknown_corr.yaml"
    unknown_corr.write_text(
        """
name: bad_corr_profile
description: Uses an unregistered corruption
use_case: Testing validation
is_approximation: true
pipeline:
  - corruption: quantum_teleporter
    severity: 3
""",
        encoding="utf-8",
    )
    with pytest.raises(ProfileValidationError, match="Unknown corruption"):
        load_profile(unknown_corr)

    bad_param = tmp_path / "bad_param.yaml"
    bad_param.write_text(
        """
name: bad_param_profile
description: Uses an invalid parameter
use_case: Testing validation
is_approximation: true
pipeline:
  - corruption: gaussian_noise
    severity: 3
    params:
      std: -1.0
""",
        encoding="utf-8",
    )
    with pytest.raises(ProfileValidationError, match="std must be finite"):
        load_profile(bad_param)

    with pytest.raises(ProfileValidationError, match="Invalid degradation profile schema"):
        validate_profile(
            {
                "name": "not_approx",
                "description": "Claims physical accuracy",
                "use_case": "Test",
                "is_approximation": False,
                "pipeline": [{"corruption": "gaussian_noise", "severity": 2}],
            }
        )
