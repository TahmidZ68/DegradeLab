"""Tests for the Typer + Rich CLI and installed package entry point."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from degradelab import DegradationPipeline, __version__
from degradelab.cli.app import app
from degradelab.datasets import DatasetManifest
from degradelab.evaluation import EvaluationReport
from degradelab.utils.io import load_image, save_image
from degradelab.utils.metadata import metadata_path_for_image

runner = CliRunner()


@pytest.mark.parametrize(
    "args",
    [
        ["--help"],
        ["list", "--help"],
        ["list", "corruptions", "--help"],
        ["list", "profiles", "--help"],
        ["apply", "--help"],
        ["profile", "--help"],
        ["profile", "apply", "--help"],
        ["profile", "inspect", "--help"],
        ["dataset", "--help"],
        ["dataset", "process", "--help"],
        ["eval", "--help"],
        ["eval", "classification", "--help"],
        ["validate", "--help"],
        ["info", "--help"],
    ],
)
def test_cli_help_at_every_level(args: list[str]) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 0
    assert "Usage:" in result.stdout


def test_cli_version_and_info() -> None:
    ver_res = runner.invoke(app, ["--version"])
    assert ver_res.exit_code == 0
    assert __version__ in ver_res.stdout

    info_res = runner.invoke(app, ["info"])
    assert info_res.exit_code == 0
    assert __version__ in info_res.stdout
    assert "Registered corruptions" in info_res.stdout
    assert "Built-in profiles" in info_res.stdout


def test_cli_list_corruptions_and_profiles() -> None:
    res_corr = runner.invoke(app, ["list", "corruptions", "--category", "noise"])
    assert res_corr.exit_code == 0
    assert "gaussian_noise" in res_corr.stdout
    assert "poisson_noise" in res_corr.stdout

    res_corr_json = runner.invoke(app, ["list", "corruptions", "--json"])
    assert res_corr_json.exit_code == 0
    parsed = json.loads(res_corr_json.stdout)
    assert any(item["name"] == "gaussian_noise" for item in parsed)

    res_bad_cat = runner.invoke(app, ["list", "corruptions", "--category", "nonexistent"])
    assert res_bad_cat.exit_code == 1

    res_prof = runner.invoke(app, ["list", "profiles"])
    assert res_prof.exit_code == 0
    assert "nighttime_surveillance" in res_prof.stdout

    res_prof_json = runner.invoke(app, ["list", "profiles", "--json"])
    assert res_prof_json.exit_code == 0
    prof_parsed = json.loads(res_prof_json.stdout)
    assert len(prof_parsed) == 7


def test_cli_apply_single_image_and_overwrite_protection(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
) -> None:
    in_file = tmp_path / "clean.png"
    out_file = tmp_path / "noisy.png"
    save_image(rgb_uint8, in_file)

    res1 = runner.invoke(
        app,
        [
            "apply",
            "--input",
            str(in_file),
            "--output",
            str(out_file),
            "--corruption",
            "gaussian_noise",
            "--severity",
            "3",
            "--seed",
            "42",
            "--param",
            "std=0.07",
            "--save-metadata",
        ],
    )
    assert res1.exit_code == 0
    assert out_file.exists()
    assert metadata_path_for_image(out_file).exists()

    # Second call without --overwrite must fail cleanly
    res_no_overwrite = runner.invoke(
        app,
        [
            "apply",
            "-i",
            str(in_file),
            "-o",
            str(out_file),
            "-c",
            "gaussian_noise",
        ],
    )
    assert res_no_overwrite.exit_code == 1

    # With --overwrite succeeds
    res_overwrite = runner.invoke(
        app,
        [
            "apply",
            "-i",
            str(in_file),
            "-o",
            str(out_file),
            "-c",
            "gaussian_noise",
            "-s",
            "2",
            "--seed",
            "42",
            "--overwrite",
        ],
    )
    assert res_overwrite.exit_code == 0

    # Invalid parameter or missing file exits with code 1
    res_missing = runner.invoke(
        app,
        ["apply", "-i", str(tmp_path / "missing.png"), "-o", str(out_file), "-c", "low_light"],
    )
    assert res_missing.exit_code == 1


def test_cli_profile_inspect_and_apply_single_and_dir(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
) -> None:
    inspect_res = runner.invoke(app, ["profile", "inspect", "nighttime_surveillance"])
    assert inspect_res.exit_code == 0
    assert "nighttime_surveillance" in inspect_res.stdout
    assert "low_light" in inspect_res.stdout

    inspect_json = runner.invoke(app, ["profile", "inspect", "low_light_mobile", "--json"])
    assert inspect_json.exit_code == 0
    assert json.loads(inspect_json.stdout)["name"] == "low_light_mobile"

    # Single-image profile apply
    in_img = tmp_path / "frame.png"
    out_img = tmp_path / "frame_night.png"
    save_image(rgb_uint8, in_img)

    dry_res = runner.invoke(
        app,
        [
            "profile",
            "apply",
            "--name",
            "nighttime_surveillance",
            "--input",
            str(in_img),
            "--output",
            str(out_img),
            "--dry-run",
        ],
    )
    assert dry_res.exit_code == 0
    assert not out_img.exists()

    apply_single = runner.invoke(
        app,
        [
            "profile",
            "apply",
            "--name",
            "nighttime_surveillance",
            "--input",
            str(in_img),
            "--output",
            str(out_img),
            "--seed",
            "77",
        ],
    )
    assert apply_single.exit_code == 0
    assert out_img.exists()

    # Directory profile apply
    ds_in = tmp_path / "ds_clean"
    ds_out = tmp_path / "ds_out"
    save_image(rgb_uint8, ds_in / "class_0/a.png")
    apply_dir = runner.invoke(
        app,
        [
            "profile",
            "apply",
            "--name",
            "foggy_environment",
            "--input",
            str(ds_in),
            "--output",
            str(ds_out),
            "--seed",
            "77",
        ],
    )
    assert apply_dir.exit_code == 0
    assert (ds_out / "class_0/a.png").exists()
    assert (ds_out / "manifest.json").exists()


def test_cli_dataset_process_and_validate(tmp_path: Path, rgb_uint8: np.ndarray) -> None:
    ds_in = tmp_path / "clean"
    ds_out = tmp_path / "degraded"
    save_image(rgb_uint8, ds_in / "cls/img1.png")
    (ds_in / "cls/bad.jpg").write_bytes(b"corrupt")

    # Missing mode fails cleanly
    bad_args = runner.invoke(
        app,
        ["dataset", "process", "-i", str(ds_in), "-o", str(ds_out)],
    )
    assert bad_args.exit_code == 1

    # Valid run with partial failure succeeds by default
    proc_res = runner.invoke(
        app,
        [
            "dataset",
            "process",
            "-i",
            str(ds_in),
            "-o",
            str(ds_out),
            "-c",
            "motion_blur",
            "-s",
            "3",
            "--seed",
            "42",
        ],
    )
    assert proc_res.exit_code == 0
    assert (ds_out / "cls/img1.png").exists()
    manifest = DatasetManifest.load(ds_out / "manifest.json")
    assert manifest.summary.processed == 1
    assert manifest.summary.failed == 1

    # --fail-on-error returns exit code 1 when any image failed
    strict_res = runner.invoke(
        app,
        [
            "dataset",
            "process",
            "-i",
            str(ds_in),
            "-o",
            str(ds_out),
            "-c",
            "motion_blur",
            "--overwrite",
            "--fail-on-error",
        ],
    )
    assert strict_res.exit_code == 1

    # Pipeline config serialization + validate + dataset process --pipeline
    pipe_file = tmp_path / "my_pipeline.json"
    DegradationPipeline([("low_light", 2), ("jpeg_compression", 3)], seed=9).save(pipe_file)

    val_ok = runner.invoke(app, ["validate", str(pipe_file)])
    assert val_ok.exit_code == 0
    assert "Valid pipeline configuration" in val_ok.stdout

    ds_out_pipe = tmp_path / "degraded_pipe"
    proc_pipe = runner.invoke(
        app,
        [
            "dataset",
            "process",
            "-i",
            str(ds_in),
            "-o",
            str(ds_out_pipe),
            "--pipeline",
            str(pipe_file),
        ],
    )
    assert proc_pipe.exit_code == 0
    assert load_image(ds_out_pipe / "cls/img1.png").shape == rgb_uint8.shape

    bad_cfg = tmp_path / "invalid.yaml"
    bad_cfg.write_text("steps:\n  - corruption: unknown_xyz\n    severity: 3\n", encoding="utf-8")
    val_bad = runner.invoke(app, ["validate", str(bad_cfg)])
    assert val_bad.exit_code == 1


def test_installed_entrypoint_executes_cli(tmp_path: Path, rgb_uint8: np.ndarray) -> None:
    venv_bin = Path(sys.executable).parent / (
        "degradelab.exe" if sys.platform.startswith("win") else "degradelab"
    )
    exe = str(venv_bin) if venv_bin.exists() else shutil.which("degradelab")
    assert exe is not None, "degradelab console entry point was not found"

    in_img = tmp_path / "entry_in.png"
    out_img = tmp_path / "entry_out.png"
    save_image(rgb_uint8, in_img)

    help_proc = subprocess.run([exe, "--help"], capture_output=True, text=True, check=False)
    assert help_proc.returncode == 0
    assert "DegradeLab" in help_proc.stdout

    apply_proc = subprocess.run(
        [
            exe,
            "apply",
            "-i",
            str(in_img),
            "-o",
            str(out_img),
            "-c",
            "gaussian_noise",
            "-s",
            "2",
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert apply_proc.returncode == 0
    assert out_img.exists()


def test_cli_eval_classification_end_to_end(tmp_path: Path) -> None:
    ds_dir = tmp_path / "val"
    for i in range(2):
        save_image(np.full((24, 24, 3), 230, dtype=np.uint8), ds_dir / "bright" / f"b{i}.png")
        save_image(np.full((24, 24, 3), 25, dtype=np.uint8), ds_dir / "dark" / f"d{i}.png")

    model_file = tmp_path / "custom_model.py"
    model_file.write_text(
        """
import numpy as np
from degradelab.evaluation import CallableClassificationAdapter

def build_model(num_classes: int, device: str) -> CallableClassificationAdapter:
    def _predict(batch: np.ndarray) -> np.ndarray:
        means = batch.mean(axis=(1, 2, 3))
        return np.stack([means - 0.5, 0.5 - means], axis=1).astype(np.float32)
    return CallableClassificationAdapter(_predict, num_classes=num_classes, device=device)
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "eval_reports"
    res = runner.invoke(
        app,
        [
            "eval",
            "classification",
            "--dataset",
            str(ds_dir),
            "--output",
            str(out_dir),
            "--model",
            f"python:{model_file}:build_model",
            "--corruption",
            "low_light",
            "--severity",
            "1,5",
            "--profile",
            "nighttime_surveillance",
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--image-size",
            "24",
            "--seed",
            "42",
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert "Classification Robustness Summary" in res.stdout
    assert (out_dir / "evaluation_report.json").exists()
    assert (out_dir / "conditions_summary.csv").exists()
    report = EvaluationReport.load_json(out_dir / "evaluation_report.json")
    assert report.clean_baseline.metrics is not None
    assert report.clean_baseline.metrics.accuracy == pytest.approx(1.0)
    assert len(report.conditions) == 3


def test_cli_usability_edge_cases_and_error_messages(
    tmp_path: Path,
    rgb_uint8: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins
    from typing import Any

    # 1. File paths containing spaces across apply, dataset process, and eval classification
    spaced_in = tmp_path / "input with spaces" / "clean image.png"
    spaced_out = tmp_path / "output with spaces" / "degraded image.png"
    save_image(rgb_uint8, spaced_in)
    res_spaces = runner.invoke(
        app,
        [
            "apply",
            "-i",
            str(spaced_in),
            "-o",
            str(spaced_out),
            "-c",
            "gaussian_noise",
            "-s",
            "2",
            "--seed",
            "42",
        ],
    )
    assert res_spaces.exit_code == 0
    assert spaced_out.exists()

    # 2. Invalid severity values fail cleanly
    bad_sev_apply = runner.invoke(
        app,
        [
            "apply",
            "-i",
            str(spaced_in),
            "-o",
            str(tmp_path / "s6.png"),
            "-c",
            "gaussian_noise",
            "-s",
            "6",
        ],
    )
    assert bad_sev_apply.exit_code != 0

    bad_sev_eval = runner.invoke(
        app,
        [
            "eval",
            "classification",
            "-d",
            str(tmp_path),
            "-o",
            str(tmp_path / "e_out"),
            "-m",
            "python:x:y",
            "-s",
            "0",
        ],
    )
    assert bad_sev_eval.exit_code == 1
    assert "between 1 and 5" in bad_sev_eval.output

    # 3. Unsupported output extension & directory-vs-file mismatches fail without traceback
    bad_ext = runner.invoke(
        app,
        [
            "apply",
            "-i",
            str(spaced_in),
            "-o",
            str(tmp_path / "bad_out.xyz"),
            "-c",
            "gaussian_noise",
            "-s",
            "2",
        ],
    )
    assert bad_ext.exit_code == 1
    assert bad_ext.exception is None or isinstance(bad_ext.exception, SystemExit)
    assert "Unsupported output image format" in bad_ext.output

    dir_as_in = runner.invoke(
        app,
        [
            "apply",
            "-i",
            str(tmp_path / "input with spaces"),
            "-o",
            str(tmp_path / "x.png"),
            "-c",
            "gaussian_noise",
        ],
    )
    assert dir_as_in.exit_code == 1
    assert "directory, not an image file" in dir_as_in.output

    # 4. Unsupported-only / empty dataset warns cleanly with zero traceback
    unsup_dir = tmp_path / "unsupported_only"
    unsup_dir.mkdir()
    (unsup_dir / "notes.txt").write_text("not an image", encoding="utf-8")
    unsup_res = runner.invoke(
        app,
        [
            "dataset",
            "process",
            "-i",
            str(unsup_dir),
            "-o",
            str(tmp_path / "unsup_out"),
            "-c",
            "gaussian_noise",
            "-s",
            "2",
        ],
    )
    assert unsup_res.exit_code == 0
    assert "Supported formats:" in unsup_res.output

    # 5. Missing optional dependency reports actionable install hint cleanly
    real_import = builtins.__import__

    def _block_torch(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch" or name.startswith("torch."):
            raise ImportError("Simulated missing torch")
        return real_import(name, *args, **kwargs)

    ds_dir = tmp_path / "cls ds with spaces"
    save_image(rgb_uint8, ds_dir / "c0" / "a.png")
    save_image(rgb_uint8, ds_dir / "c1" / "b.png")
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_torch)
    missing_tv = runner.invoke(
        app,
        [
            "eval",
            "classification",
            "-d",
            str(ds_dir),
            "-o",
            str(tmp_path / "tv_out"),
            "-m",
            "torchvision:resnet18",
        ],
    )
    assert missing_tv.exit_code == 1
    assert "degradelab[torch]" in missing_tv.output

    # 6. Simulated PermissionError produces clean CLI failure instead of unhandled traceback
    import importlib

    cli_mod = importlib.import_module("degradelab.cli.app")

    def _deny_save(*_args: Any, **_kwargs: Any) -> Path:
        raise PermissionError("Simulated read-only destination")

    monkeypatch.setattr(cli_mod, "save_image", _deny_save)
    perm_res = runner.invoke(
        app,
        [
            "apply",
            "-i",
            str(spaced_in),
            "-o",
            str(tmp_path / "perm.png"),
            "-c",
            "gaussian_noise",
            "-s",
            "2",
        ],
    )
    assert perm_res.exit_code == 1
    assert "Simulated read-only destination" in perm_res.output
