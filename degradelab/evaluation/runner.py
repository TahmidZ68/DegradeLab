"""Experiment runner coordinating reproducible clean vs degraded model evaluations."""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from degradelab.core.base import EvaluationError
from degradelab.core.pipeline import DegradationPipeline
from degradelab.core.registry import CorruptionRegistry
from degradelab.evaluation.base import LabeledImageDataset, LabeledSample
from degradelab.evaluation.classification import (
    ClassificationEvaluationOutput,
    ClassificationEvaluator,
    ClassificationModelAdapter,
)
from degradelab.evaluation.config import ClassificationExperimentConfig
from degradelab.evaluation.report import (
    ConditionEvaluationResult,
    ConditionType,
    EvaluationReport,
    ReportStatus,
    save_csv_tables,
)
from degradelab.metrics.classification import (
    METRIC_DEFINITIONS,
    RobustnessAggregateSummary,
    absolute_accuracy_drop,
    relative_accuracy_drop,
)
from degradelab.utils.metadata import utc_timestamp_iso


def _build_aggregate_summary(
    clean_accuracy: float,
    conditions: list[ConditionEvaluationResult],
) -> RobustnessAggregateSummary:
    completed = [c for c in conditions if c.status == "completed" and c.metrics is not None]
    failed = [c for c in conditions if c.status == "failed"]

    if not completed:
        return RobustnessAggregateSummary(
            clean_accuracy=clean_accuracy,
            num_conditions_total=len(conditions),
            num_conditions_completed=0,
            num_conditions_failed=len(failed),
        )

    accs = [c.metrics.accuracy for c in completed if c.metrics is not None]
    abs_drops = [
        c.absolute_accuracy_drop
        for c in completed
        if c.absolute_accuracy_drop is not None
    ]
    rel_drops = [
        c.relative_accuracy_drop
        for c in completed
        if c.relative_accuracy_drop is not None
    ]

    by_corruption: dict[str, list[float]] = defaultdict(list)
    by_corruption_drop: dict[str, list[float]] = defaultdict(list)
    by_severity: dict[int, list[float]] = defaultdict(list)
    by_severity_drop: dict[int, list[float]] = defaultdict(list)

    for c in completed:
        assert c.metrics is not None
        if c.corruption is not None:
            by_corruption[c.corruption].append(c.metrics.accuracy)
            if c.absolute_accuracy_drop is not None:
                by_corruption_drop[c.corruption].append(c.absolute_accuracy_drop)
        if c.severity is not None:
            by_severity[c.severity].append(c.metrics.accuracy)
            if c.absolute_accuracy_drop is not None:
                by_severity_drop[c.severity].append(c.absolute_accuracy_drop)

    return RobustnessAggregateSummary(
        clean_accuracy=clean_accuracy,
        num_conditions_total=len(conditions),
        num_conditions_completed=len(completed),
        num_conditions_failed=len(failed),
        mean_corrupted_accuracy=float(sum(accs) / len(accs)),
        min_corrupted_accuracy=float(min(accs)),
        max_corrupted_accuracy=float(max(accs)),
        mean_absolute_accuracy_drop=(
            float(sum(abs_drops) / len(abs_drops)) if abs_drops else None
        ),
        mean_relative_accuracy_drop=(
            float(sum(rel_drops) / len(rel_drops)) if rel_drops else None
        ),
        per_corruption_mean_accuracy={
            k: float(sum(v) / len(v)) for k, v in sorted(by_corruption.items())
        },
        per_corruption_mean_absolute_drop={
            k: float(sum(v) / len(v)) for k, v in sorted(by_corruption_drop.items())
        },
        per_severity_mean_accuracy={
            k: float(sum(v) / len(v)) for k, v in sorted(by_severity.items())
        },
        per_severity_mean_absolute_drop={
            k: float(sum(v) / len(v)) for k, v in sorted(by_severity_drop.items())
        },
    )


class EvaluationRunner:
    """Coordinates reproducible clean and degraded model evaluation experiments."""

    def __init__(
        self,
        config: ClassificationExperimentConfig,
        model: ClassificationModelAdapter,
        *,
        registry: CorruptionRegistry | None = None,
    ) -> None:
        self.config = config
        self.model = model
        self._registry = registry
        self.evaluator = ClassificationEvaluator(
            preprocessing=config.preprocessing,
            batch_size=config.batch_size,
        )

    def _evaluate_condition(
        self,
        *,
        condition_id: str,
        condition_type: ConditionType,
        samples: list[LabeledSample],
        class_names: list[str],
        dataset_source: str,
        clean_accuracy: float | None = None,
        pipeline: DegradationPipeline | None = None,
        corruption: str | None = None,
        severity: int | None = None,
        profile_name: str | None = None,
        expected_image_ids: list[str] | None = None,
    ) -> tuple[ConditionEvaluationResult, ClassificationEvaluationOutput | None]:
        start_ns = time.perf_counter_ns()
        try:
            output = self.evaluator.evaluate(
                samples,
                self.model,
                class_names=class_names,
                transform_fn=pipeline,
                seed=self.config.seed,
            )
            if expected_image_ids is not None and output.image_ids != expected_image_ids:
                raise EvaluationError(
                    f"Image ID alignment mismatch for condition '{condition_id}'."
                )
            duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            abs_drop = (
                absolute_accuracy_drop(clean_accuracy, output.metrics.accuracy)
                if clean_accuracy is not None
                else 0.0
            )
            rel_drop = (
                relative_accuracy_drop(clean_accuracy, output.metrics.accuracy)
                if clean_accuracy is not None
                else 0.0
            )
            return (
                ConditionEvaluationResult(
                    condition_id=condition_id,
                    condition_type=condition_type,
                    corruption=corruption,
                    severity=severity,
                    profile_name=profile_name,
                    dataset_source=dataset_source,
                    status="completed",
                    num_samples=output.metrics.num_samples,
                    matched_image_ids_count=len(output.image_ids),
                    metrics=output.metrics,
                    absolute_accuracy_drop=abs_drop,
                    relative_accuracy_drop=rel_drop,
                    duration_ms=round(duration_ms, 3),
                    pipeline_config=pipeline.to_dict() if pipeline is not None else None,
                ),
                output,
            )
        except Exception as exc:
            if self.config.fail_fast:
                raise
            duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return (
                ConditionEvaluationResult(
                    condition_id=condition_id,
                    condition_type=condition_type,
                    corruption=corruption,
                    severity=severity,
                    profile_name=profile_name,
                    dataset_source=dataset_source,
                    status="failed",
                    num_samples=len(samples),
                    matched_image_ids_count=0,
                    metrics=None,
                    absolute_accuracy_drop=None,
                    relative_accuracy_drop=None,
                    duration_ms=round(duration_ms, 3),
                    pipeline_config=pipeline.to_dict() if pipeline is not None else None,
                    error=str(exc),
                ),
                None,
            )

    def run(self) -> EvaluationReport:
        """Execute clean baseline and all configured degraded conditions, exporting reports."""
        dataset = LabeledImageDataset(
            self.config.dataset_dir,
            class_names=self.config.class_names,
        )

        # Clean baseline always runs first and must succeed
        clean_result, clean_output = self._evaluate_condition(
            condition_id="clean",
            condition_type="clean",
            samples=dataset.samples,
            class_names=dataset.class_names,
            dataset_source=str(dataset.root_dir),
            clean_accuracy=None,
        )
        if (
            clean_result.status != "completed"
            or clean_result.metrics is None
            or clean_output is None
        ):
            raise EvaluationError(f"Clean baseline evaluation failed: {clean_result.error}")

        clean_acc = clean_result.metrics.accuracy
        clean_ids = clean_output.image_ids

        predictions_store: dict[str, list[dict[str, Any]]] | None = (
            {} if self.config.save_predictions else None
        )
        if predictions_store is not None:
            predictions_store["clean"] = [
                {"image_id": img_id, "y_true": yt, "y_pred": yp}
                for img_id, yt, yp in zip(
                    clean_output.image_ids,
                    clean_output.y_true,
                    clean_output.y_pred,
                    strict=True,
                )
            ]

        conditions: list[ConditionEvaluationResult] = []

        # 1. Corruption x Severity sweep
        for corruption_name in self.config.corruptions:
            for severity in self.config.severities:
                condition_id = f"{corruption_name}_s{severity}"
                pipeline = DegradationPipeline(
                    [(corruption_name, severity)],
                    seed=self.config.seed,
                    name=condition_id,
                    registry=self._registry,
                )
                cond_res, cond_out = self._evaluate_condition(
                    condition_id=condition_id,
                    condition_type="corruption",
                    samples=dataset.samples,
                    class_names=dataset.class_names,
                    dataset_source=str(dataset.root_dir),
                    clean_accuracy=clean_acc,
                    pipeline=pipeline,
                    corruption=corruption_name,
                    severity=severity,
                    expected_image_ids=clean_ids,
                )
                conditions.append(cond_res)
                if predictions_store is not None and cond_out is not None:
                    predictions_store[condition_id] = [
                        {"image_id": img_id, "y_true": yt, "y_pred": yp}
                        for img_id, yt, yp in zip(
                            cond_out.image_ids,
                            cond_out.y_true,
                            cond_out.y_pred,
                            strict=True,
                        )
                    ]

        # 2. YAML Degradation Profiles
        for profile_ref in self.config.profiles:
            condition_id = f"profile:{Path(profile_ref).stem}"
            pipeline = DegradationPipeline(
                profile=profile_ref,
                seed=self.config.seed,
                registry=self._registry,
            )
            cond_res, cond_out = self._evaluate_condition(
                condition_id=condition_id,
                condition_type="profile",
                samples=dataset.samples,
                class_names=dataset.class_names,
                dataset_source=str(dataset.root_dir),
                clean_accuracy=clean_acc,
                pipeline=pipeline,
                profile_name=pipeline.name,
                expected_image_ids=clean_ids,
            )
            conditions.append(cond_res)
            if predictions_store is not None and cond_out is not None:
                predictions_store[condition_id] = [
                    {"image_id": img_id, "y_true": yt, "y_pred": yp}
                    for img_id, yt, yp in zip(
                        cond_out.image_ids,
                        cond_out.y_true,
                        cond_out.y_pred,
                        strict=True,
                    )
                ]

        # 3. Pre-degraded dataset directories aligned 1-to-1 by image_id
        for spec in self.config.pre_degraded_datasets:
            condition_id = f"pre_degraded:{spec.name}"
            try:
                aligned_samples = dataset.align_pre_degraded_directory(spec.path)
            except Exception as exc:
                if self.config.fail_fast:
                    raise
                conditions.append(
                    ConditionEvaluationResult(
                        condition_id=condition_id,
                        condition_type="pre_degraded_dir",
                        dataset_source=str(spec.path),
                        status="failed",
                        num_samples=0,
                        matched_image_ids_count=0,
                        duration_ms=0.0,
                        error=str(exc),
                    )
                )
                continue

            cond_res, cond_out = self._evaluate_condition(
                condition_id=condition_id,
                condition_type="pre_degraded_dir",
                samples=aligned_samples,
                class_names=dataset.class_names,
                dataset_source=str(spec.path),
                clean_accuracy=clean_acc,
                expected_image_ids=clean_ids,
            )
            conditions.append(cond_res)
            if predictions_store is not None and cond_out is not None:
                predictions_store[condition_id] = [
                    {"image_id": img_id, "y_true": yt, "y_pred": yp}
                    for img_id, yt, yp in zip(
                        cond_out.image_ids,
                        cond_out.y_true,
                        cond_out.y_pred,
                        strict=True,
                    )
                ]

        aggregate = _build_aggregate_summary(clean_acc, conditions)
        report_status: ReportStatus
        if aggregate.num_conditions_failed == 0:
            report_status = "completed"
        elif aggregate.num_conditions_completed > 0 or not conditions:
            report_status = "partial_failure"
        else:
            report_status = "failed"

        notes = [
            f"Evaluation split label: '{self.config.split_label}'. Clean and degraded "
            "conditions were evaluated without training-time augmentation.",
            "Identical deterministic preprocessing was applied to clean and corrupted images: "
            f"{self.config.preprocessing.model_dump(mode='json')}.",
            "All clean and degraded evaluations matched identical image_id ordering.",
            "DegradeLab aggregate accuracy metrics are not ImageNet-C mCE and do not claim "
            "ImageNet-C benchmark protocol compatibility.",
        ]
        if clean_acc == 0.0:
            notes.append(
                "Clean baseline accuracy is 0.0; relative_accuracy_drop is reported as null."
            )

        report = EvaluationReport(
            experiment_name=self.config.experiment_name,
            status=report_status,
            created_at_utc=utc_timestamp_iso(),
            model_name=self.model.model_name,
            device=self.model.device,
            dataset_dir=str(dataset.root_dir),
            split_label=self.config.split_label,
            class_names=dataset.class_names,
            base_seed=self.config.seed,
            methodology_notes=notes,
            metric_definitions=METRIC_DEFINITIONS,
            experiment_config=self.config.model_dump(mode="json"),
            clean_baseline=clean_result,
            conditions=conditions,
            aggregate_summary=aggregate,
            predictions=predictions_store,
        )

        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.config.save_json:
            report.save_json(out_dir / "evaluation_report.json", overwrite=self.config.overwrite)
        if self.config.save_csv:
            save_csv_tables(report, out_dir, overwrite=self.config.overwrite)

        return report
