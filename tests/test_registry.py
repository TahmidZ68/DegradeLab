"""Tests for CorruptionRegistry."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from degradelab.core.base import BaseCorruption, DuplicateCorruptionError, UnknownCorruptionError
from degradelab.core.config import SeveritySpec
from degradelab.core.registry import CorruptionRegistry


class _SampleCorruption(BaseCorruption):
    name = "sample_corr"
    category = "noise"
    description = "Sample corruption for registry tests."

    def severity_schedule(self) -> dict[int, SeveritySpec]:
        return {
            lvl: SeveritySpec(level=lvl, params={"k": lvl}, calibration_note=f"s{lvl}")
            for lvl in range(1, 6)
        }

    def _apply(
        self,
        image: np.ndarray,
        params: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        return image


def test_registry_register_get_and_list() -> None:
    reg = CorruptionRegistry()
    reg.register(_SampleCorruption)

    assert "sample_corr" in reg
    assert reg.has("sample_corr")
    assert len(reg) == 1
    assert reg.list_names() == ["sample_corr"]
    assert reg.list_names(category="noise") == ["sample_corr"]
    assert reg.list_names(category="blur") == []
    assert reg.list_categories() == ["noise"]

    instance = reg.get("sample_corr")
    assert isinstance(instance, _SampleCorruption)
    assert instance.info().name == "sample_corr"


def test_registry_duplicate_and_unknown_errors() -> None:
    reg = CorruptionRegistry()
    reg.register(_SampleCorruption)

    with pytest.raises(DuplicateCorruptionError):
        reg.register(_SampleCorruption)

    reg.register(_SampleCorruption, overwrite=True)

    with pytest.raises(UnknownCorruptionError):
        reg.get("nonexistent")


def test_registry_validates_incomplete_schedule() -> None:
    class _BadSchedule(BaseCorruption):
        name = "bad_schedule"
        category = "noise"
        description = "Missing level 5."

        def severity_schedule(self) -> dict[int, SeveritySpec]:
            return {
                lvl: SeveritySpec(level=lvl, params={}, calibration_note="x")
                for lvl in range(1, 5)
            }

        def _apply(
            self,
            image: np.ndarray,
            params: dict[str, Any],
            rng: np.random.Generator,
        ) -> np.ndarray:
            return image

    reg = CorruptionRegistry()
    with pytest.raises(ValueError, match=r"levels 1\.\.5"):
        reg.register(_BadSchedule)
