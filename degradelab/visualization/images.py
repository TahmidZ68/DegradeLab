"""Image, severity grid, corruption grid, pipeline, and profile visualizations."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from degradelab.core.base import restore_image_format, validate_and_normalize_image
from degradelab.core.pipeline import DegradationPipeline
from degradelab.core.random import SeedManager
from degradelab.core.registry import registry
from degradelab.profiles.schema import DegradationProfile, load_profile
from degradelab.visualization._backend import (
    PUBLICATION_RC,
    create_publication_figure,
    import_matplotlib,
    prepare_display_image,
    save_figure,
)


def _render_image_on_axis(ax: Any, image: np.ndarray, title: str) -> None:
    disp, cmap = prepare_display_image(image)
    if cmap is not None:
        ax.imshow(disp, cmap=cmap, vmin=0.0, vmax=1.0)
    else:
        ax.imshow(disp)
    ax.set_title(title, pad=6)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_comparison(
    clean: np.ndarray,
    degraded: np.ndarray,
    *,
    title: str | None = None,
    clean_label: str = "Original",
    degraded_label: str = "Degraded",
    figsize: tuple[float, float] = (8.0, 4.2),
    output_path: str | Path | None = None,
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Plot clean and degraded images side-by-side without modifying inputs."""
    mpl, _, _ = import_matplotlib()
    with mpl.rc_context(PUBLICATION_RC):
        _, fig, axes = create_publication_figure(1, 2, figsize=figsize)
        _render_image_on_axis(axes[0], clean, clean_label)
        _render_image_on_axis(axes[1], degraded, degraded_label)
        if title:
            fig.suptitle(title, fontweight="bold")
        if output_path is not None:
            save_figure(fig, output_path, dpi=dpi, overwrite=overwrite)
    return fig


def plot_severity_grid(
    image: np.ndarray,
    corruption: str,
    *,
    severities: Sequence[int] = (1, 2, 3, 4, 5),
    seed: int = 42,
    include_clean: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    output_path: str | Path | None = None,
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Plot an original image alongside a sweep of severity levels for ``corruption``."""
    mpl, _, _ = import_matplotlib()
    corr = registry.get(corruption)
    panels: list[tuple[str, np.ndarray]] = []
    if include_clean:
        panels.append(("Clean", image))
    for sev in severities:
        degraded = corr.apply(image, severity=sev, seed=seed)
        panels.append((f"Severity {sev}", degraded))

    ncols = len(panels)
    resolved_figsize = figsize or (max(3.0, 2.7 * ncols), 3.4)
    with mpl.rc_context(PUBLICATION_RC):
        _, fig, axes = create_publication_figure(1, ncols, figsize=resolved_figsize)
        ax_list = [axes] if ncols == 1 else list(axes)
        for ax, (label, panel_img) in zip(ax_list, panels, strict=True):
            _render_image_on_axis(ax, panel_img, label)
        fig.suptitle(title or f"Severity Sweep: {corruption} (seed={seed})", fontweight="bold")
        if output_path is not None:
            save_figure(fig, output_path, dpi=dpi, overwrite=overwrite)
    return fig


def plot_corruption_grid(
    image: np.ndarray,
    corruptions: Sequence[str],
    *,
    severity: int = 3,
    seed: int = 42,
    ncols: int = 4,
    include_clean: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    output_path: str | Path | None = None,
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Plot a grid comparing multiple corruptions applied at ``severity``."""
    mpl, _, _ = import_matplotlib()
    panels: list[tuple[str, np.ndarray]] = []
    if include_clean:
        panels.append(("Clean", image))
    for name in corruptions:
        corr = registry.get(name)
        panels.append((name, corr.apply(image, severity=severity, seed=seed)))

    total = len(panels)
    cols = max(1, min(ncols, total))
    rows = math.ceil(total / cols)
    resolved_figsize = figsize or (3.0 * cols, 3.1 * rows)
    with mpl.rc_context(PUBLICATION_RC):
        _, fig, axes = create_publication_figure(rows, cols, figsize=resolved_figsize)
        flat_axes = [axes] if total == 1 else list(np.ravel(axes))
        for idx, ax in enumerate(flat_axes):
            if idx < total:
                label, panel_img = panels[idx]
                _render_image_on_axis(ax, panel_img, label)
            else:
                ax.axis("off")
        fig.suptitle(
            title or f"Corruption Comparison (severity={severity}, seed={seed})",
            fontweight="bold",
        )
        if output_path is not None:
            save_figure(fig, output_path, dpi=dpi, overwrite=overwrite)
    return fig


def plot_pipeline_steps(
    image: np.ndarray,
    pipeline: DegradationPipeline,
    *,
    seed: int | None = None,
    image_id: str | None = None,
    ncols: int = 4,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    output_path: str | Path | None = None,
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Visualize the input image and each intermediate output along ``pipeline``."""
    mpl, _, _ = import_matplotlib()
    active_seed = seed if seed is not None else pipeline.seed
    seed_manager = SeedManager.create(active_seed)
    effective_id = image_id if image_id is not None else "default"

    norm_img, fmt = validate_and_normalize_image(image)
    panels: list[tuple[str, np.ndarray]] = [("0. Input", image)]
    current = norm_img.copy()
    current_alpha = fmt.alpha_channel

    enabled_steps = [s for s in pipeline.steps if s.enabled]
    for step_idx, step in enumerate(enabled_steps):
        corr = registry.get(step.corruption)
        step_rng, step_seed = seed_manager.generator_for_step(
            step_idx,
            step.corruption,
            image_id=effective_id,
        )
        resolved = pipeline._resolve_step_params(step, step_seed)
        current, current_alpha = corr._apply_with_optional_alpha(
            current.copy(),
            current_alpha,
            resolved,
            step_rng,
        )
        current = np.clip(np.asarray(current, dtype=np.float32), 0.0, 1.0)
        step_img = restore_image_format(current, replace(fmt, alpha_channel=current_alpha))
        panels.append((f"{step_idx + 1}. {step.corruption} (s={step.severity})", step_img))

    total = len(panels)
    cols = max(1, min(ncols, total))
    rows = math.ceil(total / cols)
    resolved_figsize = figsize or (3.1 * cols, 3.2 * rows)
    with mpl.rc_context(PUBLICATION_RC):
        _, fig, axes = create_publication_figure(rows, cols, figsize=resolved_figsize)
        flat_axes = [axes] if total == 1 else list(np.ravel(axes))
        for idx, ax in enumerate(flat_axes):
            if idx < total:
                label, panel_img = panels[idx]
                _render_image_on_axis(ax, panel_img, label)
            else:
                ax.axis("off")
        pipe_label = pipeline.name or "DegradationPipeline"
        fig.suptitle(
            title or f"Pipeline Progression: {pipe_label} (seed={seed_manager.base_seed})",
            fontweight="bold",
        )
        if output_path is not None:
            save_figure(fig, output_path, dpi=dpi, overwrite=overwrite)
    return fig


def plot_profile(
    image: np.ndarray,
    profile: DegradationProfile | str | Path,
    *,
    seed: int | None = None,
    image_id: str | None = None,
    ncols: int = 4,
    figsize: tuple[float, float] | None = None,
    output_path: str | Path | None = None,
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Visualize a YAML degradation profile step-by-step on ``image``."""
    loaded = profile if isinstance(profile, DegradationProfile) else load_profile(profile)
    pipeline = DegradationPipeline(profile=loaded, seed=seed)
    return plot_pipeline_steps(
        image,
        pipeline,
        seed=seed,
        image_id=image_id,
        ncols=ncols,
        title=f"Profile: {loaded.name} (synthetic approximation)",
        figsize=figsize,
        output_path=output_path,
        dpi=dpi,
        overwrite=overwrite,
    )
