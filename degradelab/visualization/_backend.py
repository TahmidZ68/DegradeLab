"""Lazy Matplotlib backend and figure export utilities."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from degradelab.core.base import OptionalDependencyError, validate_and_normalize_image

PUBLICATION_RC: dict[str, Any] = {
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "savefig.bbox": "tight",
}


def import_matplotlib() -> tuple[Any, Any, Any]:
    """Lazily import ``matplotlib``, ``Figure``, and ``FigureCanvasAgg``.

    Uses Matplotlib's object-oriented ``Figure`` + ``FigureCanvasAgg`` rather than
    ``pyplot`` figure managers so rendering works reliably in headless environments,
    virtual environments without Tcl/Tk, and multi-threaded workflows.

    Raises:
        OptionalDependencyError: If ``matplotlib`` is not installed.
    """
    try:
        import matplotlib
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise OptionalDependencyError(
            "Matplotlib is required for visualization. Install optional visualization support "
            'with: pip install "degradelab[viz]"'
        ) from exc
    return matplotlib, Figure, FigureCanvasAgg


def create_publication_figure(
    nrows: int = 1,
    ncols: int = 1,
    *,
    figsize: tuple[float, float] = (8.0, 4.5),
    rc_overrides: dict[str, Any] | None = None,
) -> tuple[Any, Any, Any]:
    """Return ``(rc_context, fig, axes)`` using headless Agg rendering."""
    mpl, figure_cls, canvas_cls = import_matplotlib()
    rc = {**PUBLICATION_RC, **(rc_overrides or {})}
    ctx = mpl.rc_context(rc)
    with ctx:
        fig = figure_cls(figsize=figsize, layout="constrained")
        canvas_cls(fig)
        axes = fig.subplots(nrows, ncols)
    return ctx, fig, axes


def save_figure(
    fig: Any,
    path: str | Path,
    *,
    dpi: int = 300,
    overwrite: bool = False,
) -> Path:
    """Save a Matplotlib figure atomically to PNG, SVG, or PDF."""
    out_path = Path(path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing figure '{out_path}'. Pass overwrite=True to replace."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower() or ".png"

    fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent,
        prefix=f".{out_path.stem}_",
        suffix=suffix,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        fig.savefig(tmp_path, dpi=dpi, bbox_inches="tight")
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def prepare_display_image(image: np.ndarray) -> tuple[np.ndarray, str | None]:
    """Return a display-ready ``float32`` copy in ``[0, 1]`` and optional colormap.

    Does not mutate the caller's input array.
    """
    norm, fmt = validate_and_normalize_image(image)
    if fmt.alpha_channel is not None:
        rgb = np.repeat(norm[:, :, np.newaxis], 3, axis=2) if norm.ndim == 2 else norm
        rgba = np.concatenate([rgb, fmt.alpha_channel[:, :, np.newaxis]], axis=2)
        return np.clip(rgba, 0.0, 1.0), None
    if norm.ndim == 2:
        return norm, "gray"
    return norm, None
