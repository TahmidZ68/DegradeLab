"""Evaluation report schemas and JSON/CSV export utilities."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from degradelab.evaluation.base import TaskType
from degradelab.metrics.classification import (
    ClassificationMetricsSummary,
    RobustnessAggregateSummary,
)
from degradelab.utils.metadata import atomic_write_text
from degradelab.version import __version__

ConditionType = Literal["clean", "corruption", "profile", "pre_degraded_dir"]
ConditionStatus = Literal["completed", "failed"]
ReportStatus = Literal["completed", "partial_failure", "failed"]


class ConditionEvaluationResult(BaseModel):
    """Evaluation outcome for a single experimental condition."""

    model_config = ConfigDict(extra="forbid")

    condition_id: str
    condition_type: ConditionType
    corruption: str | None = None
    severity: int | None = Field(default=None, ge=1, le=5)
    profile_name: str | None = None
    dataset_source: str
    status: ConditionStatus
    num_samples: int = Field(ge=0)
    matched_image_ids_count: int = Field(ge=0)
    metrics: ClassificationMetricsSummary | None = None
    absolute_accuracy_drop: float | None = None
    relative_accuracy_drop: float | None = None
    duration_ms: float = Field(ge=0.0)
    pipeline_config: dict[str, Any] | None = None
    error: str | None = None


class EvaluationReport(BaseModel):
    """Extensible, machine-readable evaluation report envelope."""

    model_config = ConfigDict(extra="forbid")

    report_version: str = "1.0"
    task_type: TaskType = "classification"
    experiment_name: str
    status: ReportStatus
    library_version: str = __version__
    created_at_utc: str
    model_name: str
    device: str
    dataset_dir: str
    split_label: str
    class_names: list[str]
    base_seed: int = Field(ge=0)
    benchmark_compatible: Literal[False] = False
    methodology_notes: list[str] = Field(default_factory=list)
    metric_definitions: dict[str, str] = Field(default_factory=dict)
    experiment_config: dict[str, Any]
    clean_baseline: ConditionEvaluationResult
    conditions: list[ConditionEvaluationResult] = Field(default_factory=list)
    aggregate_summary: RobustnessAggregateSummary
    predictions: dict[str, list[dict[str, Any]]] | None = None
    # Reserved extension container for future detection/segmentation/restoration payloads
    task_payload: dict[str, Any] = Field(default_factory=dict)

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize evaluation report to JSON."""
        return json.dumps(self.model_dump(mode="json"), indent=indent) + "\n"

    def save_json(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write report JSON atomically to ``path``."""
        return atomic_write_text(path, self.to_json(), overwrite=overwrite)

    @classmethod
    def load_json(cls, path: str | Path) -> EvaluationReport:
        """Load and validate an ``EvaluationReport`` from JSON."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Evaluation report not found: {in_path}")
        raw = json.loads(in_path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)


def _format_csv_text(headers: list[str], rows: list[list[Any]]) -> str:
    import io

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue()


def save_csv_tables(
    report: EvaluationReport,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Export machine-readable CSV tables and confusion matrices for ``report``."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}

    # 1. Per-condition summary table (clean + all conditions)
    cond_headers = [
        "condition_id",
        "condition_type",
        "corruption",
        "severity",
        "profile_name",
        "status",
        "num_samples",
        "accuracy",
        "error_rate",
        "absolute_accuracy_drop",
        "relative_accuracy_drop",
        "macro_f1",
        "weighted_f1",
        "duration_ms",
        "error",
    ]
    all_rows: list[list[Any]] = []
    for item in [report.clean_baseline, *report.conditions]:
        m = item.metrics
        all_rows.append(
            [
                item.condition_id,
                item.condition_type,
                item.corruption or "",
                item.severity if item.severity is not None else "",
                item.profile_name or "",
                item.status,
                item.num_samples,
                f"{m.accuracy:.6f}" if m is not None else "",
                f"{m.error_rate:.6f}" if m is not None else "",
                (
                    f"{item.absolute_accuracy_drop:.6f}"
                    if item.absolute_accuracy_drop is not None
                    else ""
                ),
                (
                    f"{item.relative_accuracy_drop:.6f}"
                    if item.relative_accuracy_drop is not None
                    else ""
                ),
                f"{m.macro_f1:.6f}" if m is not None else "",
                f"{m.weighted_f1:.6f}" if m is not None else "",
                f"{item.duration_ms:.3f}",
                item.error or "",
            ]
        )
    exported["conditions_summary"] = atomic_write_text(
        out_root / "conditions_summary.csv",
        _format_csv_text(cond_headers, all_rows),
        overwrite=overwrite,
    )

    # 2. Per-corruption summary table
    corr_headers = ["corruption", "mean_accuracy", "mean_absolute_accuracy_drop"]
    corr_rows = [
        [
            corr_name,
            f"{mean_acc:.6f}",
            f"{report.aggregate_summary.per_corruption_mean_absolute_drop[corr_name]:.6f}",
        ]
        for corr_name, mean_acc in sorted(
            report.aggregate_summary.per_corruption_mean_accuracy.items()
        )
    ]
    exported["per_corruption_summary"] = atomic_write_text(
        out_root / "per_corruption_summary.csv",
        _format_csv_text(corr_headers, corr_rows),
        overwrite=overwrite,
    )

    # 3. Per-severity summary table
    sev_headers = ["severity", "mean_accuracy", "mean_absolute_accuracy_drop"]
    sev_rows = [
        [
            sev,
            f"{mean_acc:.6f}",
            f"{report.aggregate_summary.per_severity_mean_absolute_drop[sev]:.6f}",
        ]
        for sev, mean_acc in sorted(
            report.aggregate_summary.per_severity_mean_accuracy.items()
        )
    ]
    exported["per_severity_summary"] = atomic_write_text(
        out_root / "per_severity_summary.csv",
        _format_csv_text(sev_headers, sev_rows),
        overwrite=overwrite,
    )

    # 4. Confusion matrices (combined JSON + per-condition CSVs)
    cm_payload: dict[str, Any] = {"class_names": report.class_names, "matrices": {}}
    cm_dir = out_root / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)
    for item in [report.clean_baseline, *report.conditions]:
        if item.metrics is None:
            continue
        cm_payload["matrices"][item.condition_id] = item.metrics.confusion_matrix
        safe_id = item.condition_id.replace("/", "_").replace(":", "_")
        cm_headers = ["true\\pred", *report.class_names]
        cm_rows = [
            [report.class_names[r_idx], *row]
            for r_idx, row in enumerate(item.metrics.confusion_matrix)
        ]
        exported[f"confusion_matrix_{safe_id}"] = atomic_write_text(
            cm_dir / f"{safe_id}.csv",
            _format_csv_text(cm_headers, cm_rows),
            overwrite=overwrite,
        )

    exported["confusion_matrices_json"] = atomic_write_text(
        out_root / "confusion_matrices.json",
        json.dumps(cm_payload, indent=2) + "\n",
        overwrite=overwrite,
    )
    return exported
