"""Tests executing all self-contained scripts in examples/."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


@pytest.mark.parametrize(
    "script_name",
    [
        "01_single_corruption.py",
        "02_pipeline_composition.py",
        "03_profile_application.py",
        "04_dataset_processing.py",
        "05_classification_evaluation.py",
        "07_benchmark_validation.py",
    ],
)
def test_core_examples_execute_cleanly(script_name: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(EXAMPLES_DIR / script_name)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{script_name} failed:\n{proc.stderr}"


@pytest.mark.parametrize(
    "script_name",
    [
        "06_visualization.py",
        "08_visual_demonstration.py",
    ],
)
def test_06_visualization_example_executes_cleanly(script_name: str) -> None:
    pytest.importorskip("matplotlib")
    proc = subprocess.run(
        [sys.executable, str(EXAMPLES_DIR / script_name)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{script_name} failed:\n{proc.stderr}"
