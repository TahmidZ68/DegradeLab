"""Typer + Rich command-line interface for DegradeLab."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import platform
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from degradelab import (
    DegradationPipeline,
    DegradeLabError,
    __version__,
    list_profiles,
    load_profile,
    registry,
)
from degradelab.datasets import DatasetManifest, process_dataset
from degradelab.evaluation import (
    ClassificationExperimentConfig,
    ClassificationModelAdapter,
    EvaluationReport,
    EvaluationRunner,
    LabeledImageDataset,
    PreDegradedDatasetSpec,
    PreprocessingConfig,
)
from degradelab.integrations import PyTorchClassificationAdapter, load_torchvision_classifier
from degradelab.profiles.schema import DegradationProfile, validate_profile
from degradelab.utils.io import SUPPORTED_IMAGE_EXTENSIONS, load_image, save_image
from degradelab.utils.metadata import metadata_path_for_image, save_metadata

app = typer.Typer(
    name="degradelab",
    help=(
        "DegradeLab: Controlled image degradation and computer vision robustness toolkit.\n\n"
        "Examples:\n"
        "  degradelab list corruptions\n"
        "  degradelab apply -i clean.png -o noisy.png -c gaussian_noise -s 3 --seed 42\n"
        "  degradelab dataset process -i ./clean -o ./degraded -p nighttime_surveillance"
    ),
    no_args_is_help=True,
    rich_markup_mode="rich",
)

list_app = typer.Typer(
    name="list",
    help="List registered corruptions and built-in degradation profiles.",
    no_args_is_help=True,
)
profile_app = typer.Typer(
    name="profile",
    help="Inspect and apply YAML degradation profiles.",
    no_args_is_help=True,
)
dataset_app = typer.Typer(
    name="dataset",
    help="Process image dataset directories non-destructively and reproducibly.",
    no_args_is_help=True,
)
eval_app = typer.Typer(
    name="eval",
    help="Evaluate computer vision model robustness under controlled degradations.",
    no_args_is_help=True,
)

app.add_typer(list_app, name="list")
app.add_typer(profile_app, name="profile")
app.add_typer(dataset_app, name="dataset")
app.add_typer(eval_app, name="eval")


def _stdout() -> Console:
    return Console()


def _stderr() -> Console:
    return Console(stderr=True)


def _fail(message: str, *, code: int = 1) -> None:
    _stderr().print(f"[bold red]Error:[/bold red] {escape(message)}")
    raise typer.Exit(code=code)


def _parse_kv_params(items: list[str] | None) -> dict[str, Any]:
    """Parse repeatable ``key=value`` CLI parameter overrides safely via YAML scalar rules."""
    if not items:
        return {}
    parsed: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            _fail(f"Invalid --param value {item!r}. Expected 'key=value' format.")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if not key:
            _fail(f"Empty parameter name in {item!r}.")
        try:
            parsed[key] = yaml.safe_load(raw_val)
        except yaml.YAMLError as exc:
            _fail(f"Failed to parse value for parameter '{key}': {exc}")
    return parsed


def _version_callback(value: bool) -> None:
    if value:
        _stdout().print(f"degradelab {__version__}")
        raise typer.Exit(code=0)


@app.callback()
def _root_callback(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show the DegradeLab version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """Root CLI callback."""
    del version


@list_app.command("corruptions")
def list_corruptions_cmd(
    category: str | None = typer.Option(
        None,
        "--category",
        "-c",
        help="Filter corruptions by category (e.g. noise, blur, lighting, weather).",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON output.",
    ),
) -> None:
    """List available corruptions registered in DegradeLab.

    Example:
      degradelab list corruptions --category noise
    """
    console = _stdout()
    if category is not None and category not in registry.list_categories():
        available_cats = ", ".join(registry.list_categories())
        _fail(f"Unknown category '{category}'. Available categories: {available_cats}.")

    infos = registry.list_info(category=category)
    if json_output:
        console.print_json(json.dumps([info.model_dump(mode="json") for info in infos]))
        return

    table = Table(title="Registered Corruptions", show_lines=False)
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Category", style="magenta", no_wrap=True)
    table.add_column("Schedule", style="green", no_wrap=True)
    table.add_column("Channels", style="yellow", no_wrap=True)
    table.add_column("Description")

    for info in infos:
        channels: list[str] = []
        if info.supports_rgb:
            channels.append("RGB")
        if info.supports_grayscale:
            channels.append("Gray")
        table.add_row(
            info.name,
            info.category,
            info.schedule_type,
            "/".join(channels),
            info.description,
        )
    console.print(table)


@list_app.command("profiles")
def list_profiles_cmd(
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON output.",
    ),
) -> None:
    """List built-in YAML degradation profiles.

    Example:
      degradelab list profiles
    """
    console = _stdout()
    profiles = [load_profile(name) for name in list_profiles()]
    if json_output:
        console.print_json(json.dumps([p.model_dump(mode="json") for p in profiles]))
        return

    table = Table(title="Built-in Degradation Profiles (Controlled Approximations)")
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Steps", justify="right", style="green")
    table.add_column("Default Seed", justify="right", style="yellow")
    table.add_column("Tags", style="magenta")
    table.add_column("Description")

    for prof in profiles:
        table.add_row(
            prof.name,
            str(len(prof.pipeline)),
            str(prof.seed) if prof.seed is not None else "-",
            ", ".join(prof.tags),
            prof.description,
        )
    console.print(table)


@app.command("apply")
def apply_cmd(
    input_path: Path = typer.Option(
        ...,
        "--input",
        "-i",
        help="Path to the clean input image file.",
    ),
    output_path: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="Destination path for the degraded image.",
    ),
    corruption: str = typer.Option(
        ...,
        "--corruption",
        "-c",
        help="Registered corruption name (see 'degradelab list corruptions').",
    ),
    severity: int = typer.Option(
        3,
        "--severity",
        "-s",
        min=1,
        max=5,
        help="Degradation severity level from 1 (mild) to 5 (severe).",
    ),
    seed: int | None = typer.Option(
        None,
        "--seed",
        help="Random seed for deterministic execution.",
    ),
    param: list[str] | None = typer.Option(
        None,
        "--param",
        "-p",
        help="Optional parameter override in key=value form (repeatable).",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Allow overwriting an existing output image.",
    ),
    save_metadata_flag: bool = typer.Option(
        False,
        "--save-metadata",
        help="Write a sidecar .meta.json provenance file next to the output image.",
    ),
    quality: int = typer.Option(
        95,
        "--quality",
        min=1,
        max=100,
        help="JPEG/WebP output quality (1-100).",
    ),
) -> None:
    """Apply a single registered corruption to one image file.

    Example:
      degradelab apply -i sample.png -o out.png -c gaussian_noise -s 3 --seed 42
    """
    console = _stdout()
    if not input_path.exists():
        _fail(f"Input image file not found: {input_path}")
    if input_path.is_dir():
        _fail(
            f"Input path is a directory, not an image file: {input_path}. "
            "Use 'degradelab dataset process' or 'degradelab profile apply' for directories."
        )
    if output_path.exists() and output_path.is_dir():
        _fail(
            f"Output path is a directory, not an image file: {output_path}. "
            "Provide an output filename such as 'output.png'."
        )
    if output_path.resolve() == input_path.resolve():
        _fail("Output path cannot match input path; source images must not be overwritten.")
    if output_path.exists() and not overwrite:
        _fail(f"Output file already exists: {output_path}. Pass --overwrite to replace.")

    overrides = _parse_kv_params(param)
    try:
        corr = registry.get(corruption)
        image = load_image(input_path, mode="preserve")
        result = corr.apply_with_metadata(
            image,
            severity=severity,
            seed=seed,
            params=overrides or None,
            image_id=input_path.name,
        )
        saved_path = save_image(result.image, output_path, overwrite=overwrite, quality=quality)
        meta_path: Path | None = None
        if save_metadata_flag:
            meta_path = save_metadata(
                result.metadata,
                metadata_path_for_image(saved_path, format="json"),
                overwrite=overwrite,
            )
    except (DegradeLabError, FileExistsError, OSError, ValueError) as exc:
        _fail(str(exc))

    record = result.metadata.transformations[0]
    console.print(
        Panel.fit(
            f"[bold green]Degradation applied successfully[/bold green]\n"
            f"Input:      {input_path}\n"
            f"Output:     {saved_path}\n"
            f"Corruption: {record.corruption} (severity {record.severity})\n"
            f"Parameters: {json.dumps(record.params)}\n"
            f"Seed:       {result.metadata.base_seed}"
            + (f"\nMetadata:   {meta_path}" if meta_path is not None else ""),
            title="DegradeLab Apply",
        )
    )


def _render_dataset_summary(console: Console, manifest: DatasetManifest) -> None:
    summary = manifest.summary
    table = Table(title="Dataset Processing Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold")
    table.add_row("Mode", "DRY RUN" if manifest.dry_run else "WRITE")
    table.add_row("Total discovered", str(summary.total_discovered))
    table.add_row("Processed", f"[green]{summary.processed}[/green]")
    table.add_row("Dry-run planned", str(summary.dry_run_planned))
    table.add_row("Skipped (existing)", str(summary.skipped_existing))
    table.add_row("Skipped (unsupported)", str(summary.skipped_unsupported))
    table.add_row(
        "Failed",
        f"[red]{summary.failed}[/red]" if summary.failed > 0 else "0",
    )
    table.add_row("Base seed", str(manifest.base_seed))
    table.add_row("Duration (ms)", f"{summary.duration_ms:.2f}")
    console.print(table)


def _run_dataset_with_progress(
    *,
    input_dir: Path,
    output_dir: Path,
    pipeline: DegradationPipeline,
    seed: int | None,
    overwrite: bool,
    dry_run: bool,
    preserve_structure: bool,
    save_sidecar_metadata: bool,
    manifest_path: Path | None,
    quality: int,
    fail_on_error: bool,
) -> DatasetManifest:
    console = _stdout()
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task_id = progress.add_task("Processing dataset...", total=None)

        def _on_progress(current: int, total: int, rel_path: Path) -> None:
            progress.update(
                task_id,
                total=total,
                completed=current,
                description=f"Processing {rel_path.name}",
            )

        manifest = process_dataset(
            input_dir=input_dir,
            output_dir=output_dir,
            pipeline=pipeline,
            seed=seed,
            overwrite=overwrite,
            dry_run=dry_run,
            preserve_structure=preserve_structure,
            save_sidecar_metadata=save_sidecar_metadata,
            manifest_path=manifest_path,
            quality=quality,
            progress_callback=_on_progress,
        )

    _render_dataset_summary(console, manifest)
    if manifest.summary.total_discovered == 0:
        console.print("[yellow]Warning:[/yellow] No files were discovered in the input directory.")
    elif (
        manifest.summary.processed == 0
        and manifest.summary.skipped_unsupported > 0
        and not dry_run
    ):
        supported = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
        console.print(
            f"[yellow]Warning:[/yellow] No supported image files were processed. "
            f"Supported formats: {supported}"
        )
    if not dry_run:
        resolved_manifest = (
            manifest_path if manifest_path is not None else (output_dir / "manifest.json")
        )
        console.print(f"Manifest written to: [cyan]{resolved_manifest}[/cyan]")
    if fail_on_error and manifest.summary.failed > 0:
        _fail(
            f"{manifest.summary.failed} image(s) failed during dataset processing.",
            code=1,
        )
    return manifest


@profile_app.command("inspect")
def profile_inspect_cmd(
    name_or_path: str = typer.Argument(
        ...,
        help="Built-in profile name or path to a custom profile YAML file.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON output.",
    ),
) -> None:
    """Inspect a degradation profile's metadata, disclaimer, and ordered steps.

    Example:
      degradelab profile inspect nighttime_surveillance
    """
    console = _stdout()
    try:
        profile = load_profile(name_or_path)
    except (DegradeLabError, FileNotFoundError, OSError) as exc:
        _fail(str(exc))

    if json_output:
        console.print_json(json.dumps(profile.model_dump(mode="json")))
        return

    console.print(
        Panel.fit(
            f"[bold cyan]{profile.name}[/bold cyan] (v{profile.version})\n"
            f"[bold]Description:[/bold] {profile.description}\n"
            f"[bold]Use case:[/bold]    {profile.use_case}\n"
            f"[bold]Seed:[/bold]        {profile.seed}\n"
            f"[bold]Tags:[/bold]        {', '.join(profile.tags) or '-'}\n"
            f"[yellow]Note:[/yellow]        {profile.disclaimer}",
            title="Profile Inspection",
        )
    )

    step_table = Table(title="Ordered Transformation Pipeline")
    step_table.add_column("#", justify="right", style="cyan")
    step_table.add_column("Corruption", style="green")
    step_table.add_column("Severity", justify="right", style="yellow")
    step_table.add_column("Enabled", justify="center")
    step_table.add_column("Overrides")

    for idx, step in enumerate(profile.pipeline):
        step_table.add_row(
            str(idx),
            step.corruption,
            str(step.severity),
            "yes" if step.enabled else "no",
            json.dumps(step.params) if step.params else "-",
        )
    console.print(step_table)


@profile_app.command("apply")
def profile_apply_cmd(
    name_or_path: str = typer.Option(
        ...,
        "--name",
        "--profile",
        "-n",
        help="Built-in profile name or path to a custom profile YAML file.",
    ),
    input_path: Path = typer.Option(
        ...,
        "--input",
        "-i",
        help="Input image file or dataset directory.",
    ),
    output_path: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="Output image file (for file input) or output directory (for directory input).",
    ),
    seed: int | None = typer.Option(
        None,
        "--seed",
        help="Override profile base seed.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Allow overwriting existing output files.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Preview execution without writing files.",
    ),
    save_metadata_flag: bool = typer.Option(
        False,
        "--save-metadata",
        help="Write sidecar .meta.json provenance files alongside degraded images.",
    ),
    manifest_path: Path | None = typer.Option(
        None,
        "--manifest",
        help="Custom path for dataset manifest JSON (directory mode only).",
    ),
    quality: int = typer.Option(
        95,
        "--quality",
        min=1,
        max=100,
        help="JPEG/WebP output quality (1-100).",
    ),
    fail_on_error: bool = typer.Option(
        False,
        "--fail-on-error",
        help="Exit with code 1 if any dataset image fails.",
    ),
) -> None:
    """Apply a YAML degradation profile to a single image or dataset directory.

    Example:
      degradelab profile apply -n nighttime_surveillance -i ./clean -o ./degraded
    """
    console = _stdout()
    if not input_path.exists():
        _fail(f"Input path not found: {input_path}")

    try:
        pipeline = DegradationPipeline(profile=name_or_path, seed=seed)
    except (DegradeLabError, FileNotFoundError, OSError) as exc:
        _fail(str(exc))

    if input_path.is_dir():
        if output_path.exists() and output_path.is_file():
            _fail(
                f"Output path exists as a file, expected a directory: {output_path}"
            )
        try:
            _run_dataset_with_progress(
                input_dir=input_path,
                output_dir=output_path,
                pipeline=pipeline,
                seed=seed,
                overwrite=overwrite,
                dry_run=dry_run,
                preserve_structure=True,
                save_sidecar_metadata=save_metadata_flag,
                manifest_path=manifest_path,
                quality=quality,
                fail_on_error=fail_on_error,
            )
        except (DegradeLabError, FileNotFoundError, OSError, ValueError) as exc:
            _fail(str(exc))
        return

    if output_path.exists() and output_path.is_dir():
        _fail(
            f"Output path is a directory, expected an image file path: {output_path}. "
            "Provide an output filename such as 'output.png'."
        )
    if output_path.resolve() == input_path.resolve():
        _fail("Output path cannot match input path; source images must not be overwritten.")
    if output_path.exists() and not overwrite:
        _fail(f"Output file already exists: {output_path}. Pass --overwrite to replace.")
    if dry_run:
        console.print(
            f"[yellow]Dry run:[/yellow] Would apply profile '{pipeline.name}' "
            f"from '{input_path}' to '{output_path}'."
        )
        return

    try:
        image = load_image(input_path, mode="preserve")
        result = pipeline.apply_with_metadata(image, image_id=input_path.name)
        saved_path = save_image(result.image, output_path, overwrite=overwrite, quality=quality)
        if save_metadata_flag:
            save_metadata(
                result.metadata,
                metadata_path_for_image(saved_path, format="json"),
                overwrite=overwrite,
            )
    except (DegradeLabError, FileExistsError, OSError, ValueError) as exc:
        _fail(str(exc))

    console.print(
        Panel.fit(
            f"[bold green]Profile applied successfully[/bold green]\n"
            f"Profile: {pipeline.name}\n"
            f"Input:   {input_path}\n"
            f"Output:  {saved_path}\n"
            f"Steps:   {len(result.metadata.transformations)}\n"
            f"Seed:    {result.metadata.base_seed}",
            title="DegradeLab Profile Apply",
        )
    )


@dataset_app.command("process")
def dataset_process_cmd(
    input_dir: Path = typer.Option(
        ...,
        "--input",
        "-i",
        help="Input directory containing clean images.",
    ),
    output_dir: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="Output directory for degraded images and manifest.",
    ),
    corruption: str | None = typer.Option(
        None,
        "--corruption",
        "-c",
        help="Single registered corruption name to apply.",
    ),
    severity: int = typer.Option(
        3,
        "--severity",
        "-s",
        min=1,
        max=5,
        help="Severity level (1-5) when --corruption is used.",
    ),
    profile: str | None = typer.Option(
        None,
        "--profile",
        "-p",
        help="Built-in profile name or path to a custom profile YAML file.",
    ),
    pipeline_config: Path | None = typer.Option(
        None,
        "--pipeline",
        help="Path to a serialized JSON/YAML PipelineConfig file.",
    ),
    seed: int | None = typer.Option(
        None,
        "--seed",
        help="Base random seed for deterministic dataset processing.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Allow overwriting existing files in the output directory.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Simulate processing and summarize planned operations without writing files.",
    ),
    flatten: bool = typer.Option(
        False,
        "--flatten",
        help="Flatten output directory instead of preserving subdirectories.",
    ),
    save_metadata_flag: bool = typer.Option(
        False,
        "--save-metadata",
        help="Save per-image .meta.json provenance sidecars.",
    ),
    manifest_path: Path | None = typer.Option(
        None,
        "--manifest",
        help="Custom output path for manifest.json (defaults to <output>/manifest.json).",
    ),
    quality: int = typer.Option(
        95,
        "--quality",
        min=1,
        max=100,
        help="JPEG/WebP output quality (1-100).",
    ),
    fail_on_error: bool = typer.Option(
        False,
        "--fail-on-error",
        help="Exit with code 1 if any image fails to process.",
    ),
) -> None:
    """Process a dataset directory recursively, preserving class labels and structure.

    Example:
      degradelab dataset process -i ./dataset/clean -o ./dataset/degraded -c motion_blur -s 3
    """
    modes_selected = sum(
        opt is not None for opt in (corruption, profile, pipeline_config)
    )
    if modes_selected != 1:
        _fail(
            "Specify exactly one of --corruption, --profile, or --pipeline."
        )

    if output_dir.exists() and output_dir.is_file():
        _fail(f"Output path exists as a file, expected a directory: {output_dir}")

    try:
        if corruption is not None:
            pipeline = DegradationPipeline([(corruption, severity)], seed=seed)
        elif profile is not None:
            pipeline = DegradationPipeline(profile=profile, seed=seed)
        else:
            assert pipeline_config is not None
            loaded = DegradationPipeline.load(pipeline_config)
            pipeline = (
                DegradationPipeline(
                    steps=loaded.steps,
                    seed=seed if seed is not None else loaded.seed,
                    name=loaded.name,
                    description=loaded.description,
                )
            )

        _run_dataset_with_progress(
            input_dir=input_dir,
            output_dir=output_dir,
            pipeline=pipeline,
            seed=seed,
            overwrite=overwrite,
            dry_run=dry_run,
            preserve_structure=not flatten,
            save_sidecar_metadata=save_metadata_flag,
            manifest_path=manifest_path,
            quality=quality,
            fail_on_error=fail_on_error,
        )
    except (DegradeLabError, FileNotFoundError, OSError, ValueError) as exc:
        _fail(str(exc))


@app.command("validate")
def validate_cmd(
    config_path: Path = typer.Argument(
        ...,
        help="Path to a YAML or JSON profile or pipeline configuration file.",
    ),
) -> None:
    """Validate a profile or pipeline configuration file against schemas and registry.

    Example:
      degradelab validate my_profile.yaml
    """
    console = _stdout()
    if not config_path.exists() or not config_path.is_file():
        _fail(f"Configuration file not found: {config_path}")

    try:
        text = config_path.read_text(encoding="utf-8")
        raw = (
            yaml.safe_load(text)
            if config_path.suffix.lower() in (".yaml", ".yml")
            else json.loads(text)
        )
    except (OSError, yaml.YAMLError, json.JSONDecodeError) as exc:
        _fail(f"Failed to parse configuration '{config_path}': {exc}")

    if not isinstance(raw, dict):
        _fail(f"Configuration '{config_path}' must contain a top-level mapping.")

    try:
        if "pipeline" in raw:
            profile_obj: DegradationProfile = validate_profile(raw)
            console.print(
                Panel.fit(
                    f"[bold green]Valid degradation profile[/bold green]\n"
                    f"File:  {config_path}\n"
                    f"Name:  {profile_obj.name}\n"
                    f"Steps: {len(profile_obj.pipeline)}\n"
                    f"Seed:  {profile_obj.seed}",
                    title="Validation Passed",
                )
            )
        elif "steps" in raw:
            pipeline_obj = DegradationPipeline.from_config(raw)
            console.print(
                Panel.fit(
                    f"[bold green]Valid pipeline configuration[/bold green]\n"
                    f"File:  {config_path}\n"
                    f"Name:  {pipeline_obj.name or '-'}\n"
                    f"Steps: {len(pipeline_obj)}\n"
                    f"Seed:  {pipeline_obj.seed}",
                    title="Validation Passed",
                )
            )
        else:
            _fail(
                "Configuration must define either 'pipeline' (profile) or 'steps' (pipeline)."
            )
    except (DegradeLabError, ValueError) as exc:
        _fail(f"Validation failed: {exc}")


@app.command("info")
def info_cmd() -> None:
    """Display DegradeLab environment, registry, and optional dependency status.

    Example:
      degradelab info
    """
    console = _stdout()
    optional_pkgs = ("torch", "torchvision", "kornia", "albumentations", "matplotlib", "pandas")
    opt_status = {
        pkg: (importlib.util.find_spec(pkg) is not None) for pkg in optional_pkgs
    }

    table = Table(title="DegradeLab System Information")
    table.add_column("Property", style="cyan")
    table.add_column("Value")
    table.add_row("DegradeLab version", __version__)
    table.add_row("Python version", platform.python_version())
    table.add_row("Platform", platform.platform())
    table.add_row("Registered corruptions", str(len(registry)))
    table.add_row("Categories", ", ".join(registry.list_categories()))
    table.add_row("Built-in profiles", str(len(list_profiles())))
    table.add_row("Supported image formats", ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS)))
    for pkg, available in opt_status.items():
        status_txt = "[green]installed[/green]" if available else "[dim]not installed[/dim]"
        table.add_row(f"Optional: {pkg}", status_txt)
    console.print(table)


def _parse_image_size(value: str | None) -> tuple[int, int] | None:
    if value is None:
        return None
    raw = value.strip().lower()
    if "x" in raw:
        parts = raw.split("x", 1)
        try:
            return (int(parts[0]), int(parts[1]))
        except ValueError as exc:
            _fail(f"Invalid --image-size {value!r}. Expected 'N' or 'HxW'.")
            raise AssertionError from exc
    try:
        side = int(raw)
        return (side, side)
    except ValueError as exc:
        _fail(f"Invalid --image-size {value!r}. Expected 'N' or 'HxW'.")
        raise AssertionError from exc


def _parse_severities_arg(items: list[str] | None) -> list[int]:
    if not items:
        return [1, 2, 3, 4, 5]
    result: list[int] = []
    for item in items:
        for token in item.split(","):
            stripped = token.strip()
            if not stripped:
                continue
            try:
                sev_val = int(stripped)
            except ValueError:
                _fail(f"Invalid severity '{stripped}'. Expected integers in 1..5.")
                raise AssertionError from None
            if sev_val < 1 or sev_val > 5:
                _fail(f"Invalid severity '{sev_val}'. Severity levels must be between 1 and 5.")
            result.append(sev_val)
    return result


def _parse_csv_list(items: list[str] | None) -> list[str]:
    if not items:
        return []
    out: list[str] = []
    for item in items:
        for token in item.split(","):
            stripped = token.strip()
            if stripped:
                out.append(stripped)
    return out


def _load_model_from_spec(
    model_spec: str,
    *,
    num_classes: int,
    device: str,
) -> ClassificationModelAdapter:
    if model_spec.startswith("torchvision:"):
        arch = model_spec.split(":", 1)[1].strip()
        if not arch:
            _fail("Empty model architecture in --model 'torchvision:<arch>'.")
        return load_torchvision_classifier(arch, num_classes=num_classes, device=device)

    if model_spec.startswith("python:"):
        target = model_spec.split(":", 1)[1].strip()
        if ":" not in target:
            _fail(
                "Invalid --model 'python:<module_or_path>:<attr>' format. "
                "Example: 'python:my_module:build_model'."
            )
        mod_ref, attr_name = target.rsplit(":", 1)
        if len(mod_ref) == 1 and mod_ref.isalpha():
            _fail(
                "Missing ':<attr>' in Windows --model path. "
                "Expected 'python:<file_path.py>:<callable>'."
            )
        if mod_ref.endswith(".py") or Path(mod_ref).exists():
            mod_path = Path(mod_ref)
            if not mod_path.exists():
                _fail(f"Python model file not found: {mod_path}")
            spec = importlib.util.spec_from_file_location("degradelab_user_model", mod_path)
            if spec is None or spec.loader is None:
                _fail(f"Unable to load Python module from '{mod_path}'.")
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(module)
            except Exception as exc:
                _fail(f"Failed to execute model module '{mod_path}': {exc}")
                raise AssertionError from exc
        else:
            try:
                module = importlib.import_module(mod_ref)
            except Exception as exc:
                _fail(f"Could not import model module '{mod_ref}': {exc}")
                raise AssertionError from exc

        if not hasattr(module, attr_name):
            _fail(f"Attribute '{attr_name}' not found in '{mod_ref}'.")
        obj = getattr(module, attr_name)
        if callable(obj) and not isinstance(obj, ClassificationModelAdapter):
            # Support factory function taking optional (num_classes, device) or 0 args
            try:
                sig = inspect.signature(obj)
                kwargs: dict[str, Any] = {}
                if "num_classes" in sig.parameters:
                    kwargs["num_classes"] = num_classes
                if "device" in sig.parameters:
                    kwargs["device"] = device
                obj = obj(**kwargs)
            except TypeError:
                # Could be a PyTorch nn.Module itself if callable
                pass

        if isinstance(obj, ClassificationModelAdapter):
            return obj
        return PyTorchClassificationAdapter(obj, num_classes=num_classes, device=device)

    _fail(
        f"Unsupported --model specification {model_spec!r}. "
        "Use 'python:<module_or_file.py>:<attr>' or 'torchvision:<arch>'."
    )
    raise AssertionError


def _render_eval_summary(console: Console, report: EvaluationReport) -> None:
    agg = report.aggregate_summary
    clean_m = report.clean_baseline.metrics
    assert clean_m is not None

    mean_corr_str = (
        f"{agg.mean_corrupted_accuracy:.4f}"
        if agg.mean_corrupted_accuracy is not None
        else "-"
    )
    mean_abs_str = (
        f"{agg.mean_absolute_accuracy_drop:.4f}"
        if agg.mean_absolute_accuracy_drop is not None
        else "-"
    )
    mean_rel_str = (
        f"{agg.mean_relative_accuracy_drop:.4f}"
        if agg.mean_relative_accuracy_drop is not None
        else "-"
    )
    console.print(
        Panel.fit(
            f"[bold cyan]{report.experiment_name}[/bold cyan] ({report.status})\n"
            f"Model:          {report.model_name} (device={report.device})\n"
            f"Dataset:        {report.dataset_dir} ({len(report.class_names)} classes)\n"
            f"Clean Accuracy: [bold green]{clean_m.accuracy:.4f}[/bold green] "
            f"(Macro F1={clean_m.macro_f1:.4f}, N={clean_m.num_samples})\n"
            f"Mean Corr Acc:  {mean_corr_str}\n"
            f"Mean Abs Drop:  {mean_abs_str}\n"
            f"Mean Rel Drop:  {mean_rel_str}",
            title="Classification Robustness Summary",
        )
    )

    if report.conditions:
        table = Table(title="Per-Condition Evaluation Results")
        table.add_column("Condition", style="cyan")
        table.add_column("Type", style="magenta")
        table.add_column("Status")
        table.add_column("Accuracy", justify="right", style="green")
        table.add_column("Abs Drop", justify="right", style="yellow")
        table.add_column("Rel Drop", justify="right")
        table.add_column("Macro F1", justify="right")

        for cond in report.conditions:
            acc_str = f"{cond.metrics.accuracy:.4f}" if cond.metrics is not None else "-"
            f1_str = f"{cond.metrics.macro_f1:.4f}" if cond.metrics is not None else "-"
            abs_str = (
                f"{cond.absolute_accuracy_drop:+.4f}"
                if cond.absolute_accuracy_drop is not None
                else "-"
            )
            rel_str = (
                f"{cond.relative_accuracy_drop:+.4f}"
                if cond.relative_accuracy_drop is not None
                else "-"
            )
            status_str = (
                "[green]completed[/green]"
                if cond.status == "completed"
                else "[red]failed[/red]"
            )
            table.add_row(
                cond.condition_id,
                cond.condition_type,
                status_str,
                acc_str,
                abs_str,
                rel_str,
                f1_str,
            )
        console.print(table)


@eval_app.command("classification")
def eval_classification_cmd(
    config_path: Path | None = typer.Option(
        None,
        "--config",
        help="Optional YAML or JSON ClassificationExperimentConfig file.",
    ),
    dataset_dir: Path | None = typer.Option(
        None,
        "--dataset",
        "-d",
        help="Clean evaluation dataset directory with class subfolders.",
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output directory for JSON/CSV evaluation reports.",
    ),
    model_spec: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Model spec: 'python:<module_or_file.py>:<callable>' or 'torchvision:<arch>'.",
    ),
    corruptions: list[str] | None = typer.Option(
        None,
        "--corruption",
        "-c",
        help="Corruption name(s) to evaluate (repeatable or comma-separated).",
    ),
    severities: list[str] | None = typer.Option(
        None,
        "--severity",
        "-s",
        help="Severity levels 1..5 (repeatable or comma-separated, default 1..5).",
    ),
    profiles: list[str] | None = typer.Option(
        None,
        "--profile",
        "-p",
        help="Degradation profile name(s) or YAML path(s) to evaluate.",
    ),
    pre_degraded: list[str] | None = typer.Option(
        None,
        "--pre-degraded",
        help="Pre-degraded dataset directory in 'name=path' form (repeatable).",
    ),
    device: str = typer.Option(
        "auto",
        "--device",
        help="Execution device ('auto', 'cpu', 'cuda').",
    ),
    batch_size: int = typer.Option(
        32,
        "--batch-size",
        min=1,
        help="Evaluation batch size.",
    ),
    image_size: str | None = typer.Option(
        None,
        "--image-size",
        help="Optional target size 'N' or 'HxW' for deterministic preprocessing.",
    ),
    color_mode: str = typer.Option(
        "rgb",
        "--color-mode",
        help="Model input color mode ('rgb' or 'grayscale').",
    ),
    seed: int = typer.Option(
        42,
        "--seed",
        min=0,
        help="Base random seed for reproducible corruption evaluation.",
    ),
    experiment_name: str = typer.Option(
        "classification_robustness",
        "--experiment-name",
        help="Name recorded in the evaluation report.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Allow overwriting existing report files in output directory.",
    ),
    continue_on_error: bool = typer.Option(
        False,
        "--continue-on-error",
        help="Record failed conditions instead of aborting on the first failure.",
    ),
) -> None:
    """Evaluate an image classification model on clean and degraded conditions.

    Example:
      degradelab eval classification -d ./val -o ./reports -m python:model.py:build -s 1,3,5
    """
    console = _stdout()
    try:
        if config_path is not None:
            if not config_path.exists():
                _fail(f"Evaluation config file not found: {config_path}")
            text = config_path.read_text(encoding="utf-8")
            raw = (
                yaml.safe_load(text)
                if config_path.suffix.lower() in (".yaml", ".yml")
                else json.loads(text)
            )
            cfg = ClassificationExperimentConfig.model_validate(raw)
            if dataset_dir is not None:
                cfg.dataset_dir = dataset_dir
            if output_dir is not None:
                cfg.output_dir = output_dir
            if overwrite:
                cfg.overwrite = True
            if continue_on_error:
                cfg.fail_fast = False
        else:
            if dataset_dir is None or output_dir is None:
                _fail("Both --dataset and --output are required when --config is not provided.")
            assert dataset_dir is not None and output_dir is not None

            pre_specs: list[PreDegradedDatasetSpec] = []
            for item in pre_degraded or []:
                if "=" not in item:
                    _fail(f"Invalid --pre-degraded value {item!r}. Expected 'name=path'.")
                name_part, path_part = item.split("=", 1)
                pre_specs.append(
                    PreDegradedDatasetSpec(name=name_part.strip(), path=Path(path_part.strip()))
                )

            if color_mode not in ("rgb", "grayscale"):
                _fail(f"Unsupported --color-mode {color_mode!r}. Expected 'rgb' or 'grayscale'.")

            prep = PreprocessingConfig(
                target_size=_parse_image_size(image_size),
                color_mode="rgb" if color_mode == "rgb" else "grayscale",
            )
            cfg = ClassificationExperimentConfig(
                experiment_name=experiment_name,
                dataset_dir=dataset_dir,
                output_dir=output_dir,
                seed=seed,
                batch_size=batch_size,
                device=device,
                preprocessing=prep,
                corruptions=_parse_csv_list(corruptions),
                severities=_parse_severities_arg(severities),
                profiles=profiles or [],
                pre_degraded_datasets=pre_specs,
                fail_fast=not continue_on_error,
                overwrite=overwrite,
            )

        dataset_preview = LabeledImageDataset(cfg.dataset_dir, class_names=cfg.class_names)
        adapter = _load_model_from_spec(
            model_spec,
            num_classes=dataset_preview.num_classes,
            device=cfg.device,
        )
        runner = EvaluationRunner(cfg, adapter)
        report = runner.run()
    except (
        DegradeLabError,
        FileExistsError,
        FileNotFoundError,
        OSError,
        ValueError,
        yaml.YAMLError,
        json.JSONDecodeError,
    ) as exc:
        _fail(str(exc))

    _render_eval_summary(console, report)
    if cfg.save_json:
        console.print(f"JSON report: [cyan]{cfg.output_dir / 'evaluation_report.json'}[/cyan]")
    if cfg.save_csv:
        console.print(f"CSV tables:  [cyan]{cfg.output_dir / 'conditions_summary.csv'}[/cyan]")
    if report.status == "failed":
        _fail("All degraded evaluation conditions failed.", code=1)


def main() -> None:
    """Console entry point for the ``degradelab`` CLI."""
    app()
