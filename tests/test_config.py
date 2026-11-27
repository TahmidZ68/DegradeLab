"""Tests for Pydantic config schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from degradelab.core.config import CorruptionStepConfig, SeveritySpec


def test_severity_spec_validates_bounds() -> None:
    spec = SeveritySpec(level=3, params={"std": 0.1}, calibration_note="Moderate noise")
    assert spec.level == 3

    with pytest.raises(ValidationError):
        SeveritySpec(level=0, params={}, calibration_note="Invalid")
    with pytest.raises(ValidationError):
        SeveritySpec(level=6, params={}, calibration_note="Invalid")
    with pytest.raises(ValidationError):
        SeveritySpec(level=True, params={}, calibration_note="Invalid")


def test_corruption_step_config_forbids_extra_fields() -> None:
    step = CorruptionStepConfig(corruption="gaussian_noise", severity=2)
    assert step.severity == 2
    assert step.enabled is True

    with pytest.raises(ValidationError):
        CorruptionStepConfig.model_validate(
            {"corruption": "gaussian_noise", "severity": 2, "unknown": 123}
        )
