"""Visualization helpers for Phase 5 classification evaluation reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from degradelab.core.base import EvaluationError
from degradelab.evaluation.report import ConditionEvaluationResult, EvaluationReport
from degradelab.visualization._backend import (
    PUBLICATION_RC,
    create_publication_figure,
    import_matplotlib,
    save_figure,
)

ReportInput = (
    EvaluationReport
    | str
    | Path
    | Sequence[EvaluationReport | str | Path]
    | Mapping[str, EvaluationReport | str | Path]
)


@dataclass(frozen=True)
class EvaluationSummaryPlots:
    """Bundle of generated evaluation figures and optional saved file paths."""

    figures: dict[str, Any]
    saved_paths: list[Path]


def _load_report(item: EvaluationReport | str | Path) -> EvaluationReport:
    if isinstance(item, EvaluationReport):
        return item
    return EvaluationReport.load_json(item)


def _coerce_named_reports(reports: ReportInput) -> dict[str, EvaluationReport]:
    if isinstance(reports, (EvaluationReport, str, Path)):
        rep = _load_report(reports)
        return {rep.model_name: rep}

    named: dict[str, EvaluationReport] = {}
    if isinstance(reports, Mapping):
        for label, item in reports.items():
            named[str(label)] = _load_report(item)
    else:
        for idx, item in enumerate(reports):
            rep = _load_report(item)
            label = rep.model_name
            if label in named:
                label = f"{rep.model_name} ({idx + 1})"
            named[label] = rep

    if not named:
        raise EvaluationError("At least one EvaluationReport must be provided.")
    return named


def plot_accuracy_vs_severity(
    reports: ReportInput,
    *,
    corruptions: Sequence[str] | None = None,
    title: str = "Classification Accuracy vs. Corruption Severity",
    figsize: tuple[float, float] = (8.5, 5.0),
    output_path: str | Path | None = None,
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Plot accuracy across severity levels 1..5 from one or more ``EvaluationReport`` objects."""
    mpl, _, _ = import_matplotlib()
    named = _coerce_named_reports(reports)

    with mpl.rc_context(PUBLICATION_RC):
        _, fig, ax = create_publication_figure(1, 1, figsize=figsize)
        has_curve = False

        if len(named) == 1:
            model_label, rep = next(iter(named.items()))
            clean_acc = (
                rep.clean_baseline.metrics.accuracy if rep.clean_baseline.metrics else None
            )
            if clean_acc is not None:
                ax.axhline(
                    clean_acc,
                    linestyle="--",
                    color="black",
                    linewidth=1.3,
                    label=f"Clean baseline ({clean_acc:.3f})",
                )
            by_corr: dict[str, dict[int, float]] = {}
            for cond in rep.conditions:
                if (
                    cond.status == "completed"
                    and cond.corruption is not None
                    and cond.severity is not None
                    and cond.metrics is not None
                ):
                    if corruptions is not None and cond.corruption not in corruptions:
                        continue
                    by_corr.setdefault(cond.corruption, {})[cond.severity] = cond.metrics.accuracy

            for corr_name in sorted(by_corr):
                sevs = sorted(by_corr[corr_name])
                vals = [by_corr[corr_name][s] for s in sevs]
                ax.plot(sevs, vals, marker="o", linewidth=1.8, label=corr_name)
                has_curve = True
            ax.set_title(f"{title}\n({model_label})", fontweight="bold")
        else:
            for model_label, rep in named.items():
                by_sev: dict[int, list[float]] = {}
                for cond in rep.conditions:
                    if (
                        cond.status == "completed"
                        and cond.severity is not None
                        and cond.metrics is not None
                    ):
                        if corruptions is not None and cond.corruption not in corruptions:
                            continue
                        by_sev.setdefault(cond.severity, []).append(cond.metrics.accuracy)
                if by_sev:
                    sevs = sorted(by_sev)
                    means = [float(np.mean(by_sev[s])) for s in sevs]
                    clean_acc = (
                        rep.clean_baseline.metrics.accuracy
                        if rep.clean_baseline.metrics
                        else float("nan")
                    )
                    ax.plot(
                        sevs,
                        means,
                        marker="o",
                        linewidth=1.8,
                        label=f"{model_label} (clean={clean_acc:.3f})",
                    )
                    has_curve = True
            ax.set_title(title, fontweight="bold")

        if not has_curve:
            raise EvaluationError("No completed severity-indexed corruption results to plot.")

        ax.set_xlabel("Severity Level")
        ax.set_ylabel("Accuracy")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="best", frameon=True)

        if output_path is not None:
            save_figure(fig, output_path, dpi=dpi, overwrite=overwrite)
    return fig


def plot_per_corruption_comparison(
    reports: ReportInput,
    *,
    metric: Literal["accuracy", "absolute_accuracy_drop"] = "accuracy",
    title: str | None = None,
    figsize: tuple[float, float] = (9.5, 5.0),
    output_path: str | Path | None = None,
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Plot per-corruption mean accuracy or accuracy drop across one or more models."""
    mpl, _, _ = import_matplotlib()
    named = _coerce_named_reports(reports)

    all_corruptions: set[str] = set()
    for rep in named.values():
        all_corruptions.update(rep.aggregate_summary.per_corruption_mean_accuracy.keys())
    if not all_corruptions:
        raise EvaluationError("No per-corruption aggregate results found in report(s).")

    categories = sorted(all_corruptions)
    x_positions = np.arange(len(categories), dtype=np.float64)
    n_models = len(named)
    bar_width = min(0.75 / max(1, n_models), 0.35)

    with mpl.rc_context(PUBLICATION_RC):
        _, fig, ax = create_publication_figure(1, 1, figsize=figsize)
        for idx, (model_label, rep) in enumerate(named.items()):
            source_map = (
                rep.aggregate_summary.per_corruption_mean_accuracy
                if metric == "accuracy"
                else rep.aggregate_summary.per_corruption_mean_absolute_drop
            )
            values = [source_map.get(c, 0.0) for c in categories]
            offset = (idx - (n_models - 1) / 2.0) * bar_width
            ax.bar(x_positions + offset, values, width=bar_width, label=model_label)

        ax.set_xticks(x_positions)
        ax.set_xticklabels(categories, rotation=25, ha="right")
        ylabel = "Mean Accuracy" if metric == "accuracy" else "Mean Absolute Accuracy Drop"
        ax.set_ylabel(ylabel)
        if metric == "accuracy":
            ax.set_ylim(0.0, 1.05)
        ax.set_title(title or f"Per-Corruption {ylabel}", fontweight="bold")
        ax.legend(loc="best", frameon=True)

        if output_path is not None:
            save_figure(fig, output_path, dpi=dpi, overwrite=overwrite)
    return fig


def plot_clean_vs_corrupted(
    reports: ReportInput,
    *,
    title: str = "Clean vs. Mean Corrupted Accuracy",
    figsize: tuple[float, float] = (8.0, 4.8),
    output_path: str | Path | None = None,
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Compare clean baseline accuracy against mean corrupted accuracy across models."""
    mpl, _, _ = import_matplotlib()
    named = _coerce_named_reports(reports)

    labels = list(named.keys())
    clean_vals = [rep.aggregate_summary.clean_accuracy for rep in named.values()]
    corr_vals = [
        rep.aggregate_summary.mean_corrupted_accuracy
        if rep.aggregate_summary.mean_corrupted_accuracy is not None
        else 0.0
        for rep in named.values()
    ]

    x_pos = np.arange(len(labels), dtype=np.float64)
    width = 0.34

    with mpl.rc_context(PUBLICATION_RC):
        _, fig, ax = create_publication_figure(1, 1, figsize=figsize)
        bars_clean = ax.bar(x_pos - width / 2.0, clean_vals, width=width, label="Clean Accuracy")
        bars_corr = ax.bar(
            x_pos + width / 2.0,
            corr_vals,
            width=width,
            label="Mean Corrupted Accuracy",
        )
        for bar in [*bars_clean, *bars_corr]:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=15 if len(labels) > 2 else 0, ha="center")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0.0, 1.12)
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="best", frameon=True)

        if output_path is not None:
            save_figure(fig, output_path, dpi=dpi, overwrite=overwrite)
    return fig


def _find_condition(report: EvaluationReport, condition_id: str) -> ConditionEvaluationResult:
    if condition_id == "clean":
        return report.clean_baseline
    for cond in report.conditions:
        if cond.condition_id == condition_id:
            return cond
    raise EvaluationError(
        f"Condition '{condition_id}' not found in evaluation report '{report.experiment_name}'."
    )


def plot_confusion_matrix(
    report: EvaluationReport | str | Path,
    *,
    condition_id: str = "clean",
    normalize: bool = False,
    title: str | None = None,
    figsize: tuple[float, float] = (6.2, 5.4),
    output_path: str | Path | None = None,
    dpi: int = 300,
    overwrite: bool = False,
) -> Any:
    """Plot an annotated confusion matrix from a saved or in-memory ``EvaluationReport``."""
    mpl, _, _ = import_matplotlib()
    rep = _load_report(report)
    cond = _find_condition(rep, condition_id)
    if cond.status != "completed" or cond.metrics is None:
        raise EvaluationError(
            f"Condition '{condition_id}' has no completed confusion matrix (status={cond.status})."
        )

    cm = np.asarray(cond.metrics.confusion_matrix, dtype=np.float64)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        display_cm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
    else:
        display_cm = cm

    with mpl.rc_context({**PUBLICATION_RC, "axes.grid": False}):
        _, fig, ax = create_publication_figure(
            1, 1, figsize=figsize, rc_overrides={"axes.grid": False}
        )
        im = ax.imshow(display_cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        classes = rep.class_names
        tick_pos = np.arange(len(classes))
        ax.set_xticks(tick_pos)
        ax.set_yticks(tick_pos)
        ax.set_xticklabels(classes, rotation=30, ha="right")
        ax.set_yticklabels(classes)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(
            title or f"Confusion Matrix: {condition_id} (acc={cond.metrics.accuracy:.3f})",
            fontweight="bold",
        )

        thresh = float(np.max(display_cm)) / 2.0 if display_cm.size else 0.5
        for i in range(display_cm.shape[0]):
            for j in range(display_cm.shape[1]):
                text_val = f"{display_cm[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
                ax.text(
                    j,
                    i,
                    text_val,
                    ha="center",
                    va="center",
                    color="white" if display_cm[i, j] > thresh else "black",
                )

        if output_path is not None:
            save_figure(fig, output_path, dpi=dpi, overwrite=overwrite)
    return fig


def plot_evaluation_summary(
    report: EvaluationReport | str | Path,
    *,
    output_dir: str | Path | None = None,
    prefix: str = "",
    formats: Sequence[str] = ("png",),
    overwrite: bool = False,
    dpi: int = 300,
) -> EvaluationSummaryPlots:
    """Generate a full suite of evaluation charts from one ``EvaluationReport``."""
    rep = _load_report(report)
    figures: dict[str, Any] = {}
    saved_paths: list[Path] = []

    if any(
        c.status == "completed" and c.severity is not None and c.corruption is not None
        for c in rep.conditions
    ):
        figures["accuracy_vs_severity"] = plot_accuracy_vs_severity(rep)
    if rep.aggregate_summary.per_corruption_mean_accuracy:
        figures["per_corruption_comparison"] = plot_per_corruption_comparison(rep)
    figures["clean_vs_corrupted"] = plot_clean_vs_corrupted(rep)
    if rep.clean_baseline.status == "completed" and rep.clean_baseline.metrics is not None:
        figures["confusion_matrix_clean"] = plot_confusion_matrix(rep, condition_id="clean")

    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        for chart_name, fig in figures.items():
            for fmt in formats:
                ext = fmt.lstrip(".")
                file_path = out_root / f"{prefix}{chart_name}.{ext}"
                saved_paths.append(save_figure(fig, file_path, dpi=dpi, overwrite=overwrite))

    return EvaluationSummaryPlots(figures=figures, saved_paths=saved_paths)
