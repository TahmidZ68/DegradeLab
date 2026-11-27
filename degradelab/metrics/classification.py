"""Explicit, documented classification robustness metrics (NumPy-only core).

Mathematical definitions:
    - Clean / Corrupted Accuracy:
      ``Acc = (1 / N) * sum_{i=1}^N I(y_pred[i] == y_true[i])``
    - Absolute Accuracy Drop:
      ``Delta_abs = Acc_clean - Acc_corrupted``
    - Relative Accuracy Drop:
      ``Delta_rel = (Acc_clean - Acc_corrupted) / Acc_clean``
      (undefined / ``None`` if ``Acc_clean == 0``)
    - Confusion Matrix ``C`` of shape ``(K, K)``:
      ``C[r, c] = count(y_true == r and y_pred == c)``
    - Per-class Precision, Recall, F1 (with ``0.0`` when denominator is ``0``):
      ``Precision_k = TP_k / (TP_k + FP_k)``
      ``Recall_k    = TP_k / (TP_k + FN_k)``
      ``F1_k        = 2 * Precision_k * Recall_k / (Precision_k + Recall_k)``
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from degradelab.core.base import EvaluationError

METRIC_DEFINITIONS: dict[str, str] = {
    "accuracy": "Fraction of exact label matches: (1/N) * sum(y_pred == y_true).",
    "absolute_accuracy_drop": (
        "clean_accuracy - corrupted_accuracy (positive indicates degradation)."
    ),
    "relative_accuracy_drop": (
        "(clean_accuracy - corrupted_accuracy) / clean_accuracy; null when clean_accuracy == 0."
    ),
    "confusion_matrix": (
        "K x K integer matrix with true class on rows and predicted class on columns."
    ),
    "macro_f1": "Unweighted arithmetic mean of per-class F1 scores across all K classes.",
    "weighted_f1": "Support-weighted mean of per-class F1 scores across all K classes.",
    "mean_corrupted_accuracy": (
        "Arithmetic mean of accuracy across evaluated corrupted conditions "
        "(distinct from official ImageNet-C mCE, which requires AlexNet-normalized error rates)."
    ),
    "baseline_normalized_corruption_error": (
        "Custom-baseline ratio sum_{s=1..5} E_{s,c}^{model} / sum_{s=1..5} E_{s,c}^{baseline}; "
        "not official ImageNet-C mCE unless baseline is ImageNet-C AlexNet on primary protocol."
    ),
    "baseline_relative_corruption_error": (
        "Custom-baseline relative ratio sum_{s=1..5}(E_{s,c}^{model} - E_clean^{model}) / "
        "sum_{s=1..5}(E_{s,c}^{baseline} - E_clean^{baseline})."
    ),
    "official_imagenet_c_mce": (
        "Official Hendrycks & Dietterich (2019) ImageNet-C mCE across the 15 primary evaluation "
        "corruptions normalized by official AlexNet top-1 error rates."
    ),
    "official_imagenet_c_relative_mce": (
        "Official Hendrycks & Dietterich (2019) ImageNet-C Relative mCE relative to "
        "AlexNet clean error (0.4355) and per-corruption AlexNet mean errors."
    ),
}


class PerClassMetrics(BaseModel):
    """Precision, recall, F1, and ground-truth support for a single class."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    class_index: int = Field(ge=0)
    class_name: str
    support: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)


class ClassificationMetricsSummary(BaseModel):
    """Complete classification metric bundle for a single evaluated condition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    num_samples: int = Field(ge=1)
    num_classes: int = Field(ge=1)
    accuracy: float = Field(ge=0.0, le=1.0)
    error_rate: float = Field(ge=0.0, le=1.0)
    macro_precision: float = Field(ge=0.0, le=1.0)
    macro_recall: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    weighted_precision: float = Field(ge=0.0, le=1.0)
    weighted_recall: float = Field(ge=0.0, le=1.0)
    weighted_f1: float = Field(ge=0.0, le=1.0)
    confusion_matrix: list[list[int]]
    per_class: list[PerClassMetrics]


class RobustnessAggregateSummary(BaseModel):
    """Aggregate robustness statistics across evaluated corruption conditions.

    Note:
        These metrics summarize DegradeLab condition accuracy and drops directly.
        They are explicitly not ImageNet-C mean Corruption Error (mCE), which
        requires AlexNet-normalized error rates under the official ImageNet-C protocol.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    clean_accuracy: float = Field(ge=0.0, le=1.0)
    num_conditions_total: int = Field(ge=0)
    num_conditions_completed: int = Field(ge=0)
    num_conditions_failed: int = Field(ge=0)
    mean_corrupted_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    min_corrupted_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    max_corrupted_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_absolute_accuracy_drop: float | None = None
    mean_relative_accuracy_drop: float | None = None
    per_corruption_mean_accuracy: dict[str, float] = Field(default_factory=dict)
    per_corruption_mean_absolute_drop: dict[str, float] = Field(default_factory=dict)
    per_severity_mean_accuracy: dict[int, float] = Field(default_factory=dict)
    per_severity_mean_absolute_drop: dict[int, float] = Field(default_factory=dict)


def _validate_label_arrays(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    t = np.asarray(y_true)
    p = np.asarray(y_pred)
    if t.ndim != 1 or p.ndim != 1:
        raise EvaluationError(
            f"y_true and y_pred must be 1D arrays, got shapes {t.shape} and {p.shape}."
        )
    if t.shape[0] != p.shape[0]:
        raise EvaluationError(
            f"y_true ({t.shape[0]}) and y_pred ({p.shape[0]}) must have equal length."
        )
    if t.shape[0] == 0:
        raise EvaluationError("Cannot compute classification metrics on an empty dataset.")
    if not np.issubdtype(t.dtype, np.integer) or not np.issubdtype(p.dtype, np.integer):
        raise EvaluationError("y_true and y_pred must contain integer class indices.")
    if int(np.min(t)) < 0 or int(np.min(p)) < 0:
        raise EvaluationError("Class indices in y_true and y_pred must be non-negative.")

    inferred = int(max(int(np.max(t)), int(np.max(p)))) + 1
    k = inferred if num_classes is None else int(num_classes)
    if k < 1:
        raise EvaluationError(f"num_classes must be >= 1, got {k}.")
    if int(np.max(t)) >= k or int(np.max(p)) >= k:
        raise EvaluationError(
            f"Label index exceeds num_classes={k}: max(y_true)={int(np.max(t))}, "
            f"max(y_pred)={int(np.max(p))}."
        )
    return t.astype(np.int64, copy=False), p.astype(np.int64, copy=False), k


def accuracy_score(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
) -> float:
    """Compute exact classification accuracy ``(1 / N) * sum(y_pred == y_true)``."""
    t, p, _ = _validate_label_arrays(y_true, y_pred)
    return float(np.mean(t == p))


def absolute_accuracy_drop(clean_accuracy: float, corrupted_accuracy: float) -> float:
    """Compute ``clean_accuracy - corrupted_accuracy``."""
    return float(clean_accuracy - corrupted_accuracy)


def relative_accuracy_drop(clean_accuracy: float, corrupted_accuracy: float) -> float | None:
    """Compute ``(clean_accuracy - corrupted_accuracy) / clean_accuracy``.

    Returns ``None`` when ``clean_accuracy == 0.0`` to avoid undefined division.
    """
    if clean_accuracy <= 0.0:
        return None
    return float((clean_accuracy - corrupted_accuracy) / clean_accuracy)


def confusion_matrix(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    *,
    num_classes: int | None = None,
) -> np.ndarray:
    """Compute integer confusion matrix of shape ``(num_classes, num_classes)``.

    Rows correspond to true class indices and columns to predicted class indices.
    """
    t, p, k = _validate_label_arrays(y_true, y_pred, num_classes=num_classes)
    flat_idx = t * k + p
    counts = np.bincount(flat_idx, minlength=k * k)
    return counts.reshape((k, k)).astype(np.int64)


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    *,
    class_names: Sequence[str] | None = None,
    num_classes: int | None = None,
) -> ClassificationMetricsSummary:
    """Compute comprehensive classification metrics from integer ground truth and predictions."""
    t, p, inferred_k = _validate_label_arrays(y_true, y_pred, num_classes=num_classes)

    if class_names is not None:
        if num_classes is not None and len(class_names) != inferred_k:
            raise EvaluationError(
                f"class_names length ({len(class_names)}) must equal num_classes ({inferred_k})."
            )
        if num_classes is None and len(class_names) < inferred_k:
            raise EvaluationError(
                f"class_names length ({len(class_names)}) is smaller than observed "
                f"label count ({inferred_k})."
            )
        k = len(class_names)
        names = list(class_names)
    else:
        k = inferred_k
        names = [f"class_{i}" for i in range(k)]

    cm = confusion_matrix(t, p, num_classes=k)
    total = int(t.shape[0])
    correct = int(np.trace(cm))
    acc = float(correct / total)

    tp = np.diag(cm).astype(np.float64)
    support_arr = cm.sum(axis=1).astype(np.float64)
    pred_arr = cm.sum(axis=0).astype(np.float64)

    precisions = np.divide(tp, pred_arr, out=np.zeros(k, dtype=np.float64), where=pred_arr > 0)
    recalls = np.divide(tp, support_arr, out=np.zeros(k, dtype=np.float64), where=support_arr > 0)
    denom = precisions + recalls
    f1s = np.divide(
        2.0 * precisions * recalls,
        denom,
        out=np.zeros(k, dtype=np.float64),
        where=denom > 0,
    )

    per_class = [
        PerClassMetrics(
            class_index=i,
            class_name=names[i],
            support=int(support_arr[i]),
            precision=float(precisions[i]),
            recall=float(recalls[i]),
            f1=float(f1s[i]),
        )
        for i in range(k)
    ]

    weights = support_arr / float(total)
    return ClassificationMetricsSummary(
        num_samples=total,
        num_classes=k,
        accuracy=acc,
        error_rate=float(1.0 - acc),
        macro_precision=float(np.mean(precisions)),
        macro_recall=float(np.mean(recalls)),
        macro_f1=float(np.mean(f1s)),
        weighted_precision=float(np.sum(precisions * weights)),
        weighted_recall=float(np.sum(recalls * weights)),
        weighted_f1=float(np.sum(f1s * weights)),
        confusion_matrix=[[int(val) for val in row] for row in cm.tolist()],
        per_class=per_class,
    )


class BaselineNormalizedErrorResult(BaseModel):
    """Corruption errors normalized against an explicit custom dataset baseline model.

    Explicitly records ``is_official_imagenet_c_mce = False`` so custom-baseline
    normalized error rates are never conflated with official ImageNet-C AlexNet mCE.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_scope: Literal["custom_baseline"] = "custom_baseline"
    is_official_imagenet_c_mce: Literal[False] = False
    baseline_name: str
    evaluation_dataset: str
    baseline_normalized_corruption_error: dict[str, float]
    mean_baseline_normalized_error: float = Field(ge=0.0)
    baseline_relative_corruption_error: dict[str, float] | None = None
    mean_baseline_relative_error: float | None = None


class ImageNetCMCEResult(BaseModel):
    """Official Hendrycks & Dietterich (2019) ImageNet-C AlexNet mCE result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_scope: Literal["official_imagenet_c_alexnet"] = "official_imagenet_c_alexnet"
    is_official_imagenet_c_mce: Literal[True] = True
    baseline_name: Literal["ImageNet-C AlexNet"] = "ImageNet-C AlexNet"
    baseline_clean_error: float = Field(ge=0.0, le=1.0)
    corruptions_evaluated: list[str]
    corruption_errors: dict[str, float]
    mce: float = Field(ge=0.0)
    relative_corruption_errors: dict[str, float] | None = None
    relative_mce: float | None = None


class MCEResult(BaseModel):
    """Legacy normalized corruption error summary with explicit baseline metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_scope: str = "custom_baseline"
    is_official_imagenet_c_mce: bool = False
    baseline_name: str
    corruption_errors: dict[str, float]
    mce: float = Field(ge=0.0)
    relative_corruption_errors: dict[str, float] | None = None
    relative_mce: float | None = None


def _extract_five_severity_errors(
    errors_by_sev: Mapping[int, float],
    *,
    corruption_name: str,
    source_label: str,
) -> list[float]:
    required = (1, 2, 3, 4, 5)
    missing = [s for s in required if s not in errors_by_sev]
    if missing:
        raise EvaluationError(
            f"{source_label} for corruption '{corruption_name}' is missing severity level(s) "
            f"{missing}; normalized error ratios require all 5 severities 1..5."
        )
    vals: list[float] = []
    for s in required:
        val = float(errors_by_sev[s])
        if not np.isfinite(val) or val < 0.0 or val > 1.0:
            raise EvaluationError(
                f"Error rate for '{corruption_name}' severity {s} must be in [0.0, 1.0], got {val}."
            )
        vals.append(val)
    return vals


def compute_baseline_normalized_corruption_error(
    model_errors_by_severity: Mapping[int, float],
    baseline_error: Mapping[int, float] | float,
    *,
    corruption_name: str = "corruption",
) -> float:
    """Compute ratio ``sum_{s=1..5} E_{s,c}^{model} / sum_{s=1..5} E_{s,c}^{baseline}``.

    When ``baseline_error`` is supplied as a 5-severity mean float, ``sum = 5 * mean``.
    """
    model_vals = _extract_five_severity_errors(
        model_errors_by_severity,
        corruption_name=corruption_name,
        source_label="Model errors",
    )
    model_sum = float(sum(model_vals))

    if isinstance(baseline_error, Mapping):
        base_vals = _extract_five_severity_errors(
            baseline_error,
            corruption_name=corruption_name,
            source_label="Baseline errors",
        )
        base_sum = float(sum(base_vals))
    else:
        mean_base = float(baseline_error)
        if not np.isfinite(mean_base) or mean_base <= 0.0 or mean_base > 1.0:
            raise EvaluationError(
                f"Baseline mean error for '{corruption_name}' must be in (0.0, 1.0], "
                f"got {mean_base}."
            )
        base_sum = 5.0 * mean_base

    if base_sum <= 0.0:
        raise EvaluationError(
            f"Baseline error sum for '{corruption_name}' must be > 0, got {base_sum}."
        )
    return float(model_sum / base_sum)


def _compute_normalized_and_relative_maps(
    model_errors_by_corruption: Mapping[str, Mapping[int, float]],
    baseline_errors_by_corruption: Mapping[str, Mapping[int, float] | float],
    *,
    model_clean_error: float | None = None,
    baseline_clean_error: float | None = None,
) -> tuple[dict[str, float], float, dict[str, float] | None, float | None]:
    if not model_errors_by_corruption:
        raise EvaluationError("model_errors_by_corruption cannot be empty.")

    ratio_map: dict[str, float] = {}
    for corr_name in sorted(model_errors_by_corruption):
        if corr_name not in baseline_errors_by_corruption:
            raise EvaluationError(
                f"Baseline errors missing for corruption '{corr_name}'."
            )
        ratio_map[corr_name] = compute_baseline_normalized_corruption_error(
            model_errors_by_corruption[corr_name],
            baseline_errors_by_corruption[corr_name],
            corruption_name=corr_name,
        )

    mean_ratio = float(sum(ratio_map.values()) / len(ratio_map))

    rel_map: dict[str, float] | None = None
    mean_rel: float | None = None
    if model_clean_error is not None or baseline_clean_error is not None:
        if model_clean_error is None or baseline_clean_error is None:
            raise EvaluationError(
                "Both model_clean_error and baseline_clean_error must be provided for relative CE."
            )
        rel_map = {}
        for corr_name in sorted(model_errors_by_corruption):
            m_vals = _extract_five_severity_errors(
                model_errors_by_corruption[corr_name],
                corruption_name=corr_name,
                source_label="Model errors",
            )
            base_entry = baseline_errors_by_corruption[corr_name]
            if isinstance(base_entry, Mapping):
                b_vals = _extract_five_severity_errors(
                    base_entry,
                    corruption_name=corr_name,
                    source_label="Baseline errors",
                )
                denom = float(sum(val - baseline_clean_error for val in b_vals))
            else:
                denom = 5.0 * (float(base_entry) - baseline_clean_error)

            if denom <= 0.0:
                raise EvaluationError(
                    f"Relative CE denominator <= 0 for '{corr_name}' ({denom:.4g})."
                )
            num = float(sum(val - model_clean_error for val in m_vals))
            rel_map[corr_name] = float(num / denom)
        mean_rel = float(sum(rel_map.values()) / len(rel_map))

    return ratio_map, mean_ratio, rel_map, mean_rel


def compute_mean_baseline_normalized_error(
    model_errors_by_corruption: Mapping[str, Mapping[int, float]],
    baseline_errors_by_corruption: Mapping[str, Mapping[int, float] | float],
    *,
    baseline_name: str,
    evaluation_dataset: str = "custom_dataset",
    model_clean_error: float | None = None,
    baseline_clean_error: float | None = None,
) -> BaselineNormalizedErrorResult:
    """Compute baseline-normalized and optional relative corruption errors for a custom baseline.

    Note:
        This computes relative performance against an arbitrary baseline model evaluated
        under identical conditions on ``evaluation_dataset``. It is **not** official
        ImageNet-C mCE (see :func:`compute_official_imagenet_c_mce`).
    """
    ratio_map, mean_ratio, rel_map, mean_rel = _compute_normalized_and_relative_maps(
        model_errors_by_corruption,
        baseline_errors_by_corruption,
        model_clean_error=model_clean_error,
        baseline_clean_error=baseline_clean_error,
    )
    return BaselineNormalizedErrorResult(
        baseline_name=baseline_name,
        evaluation_dataset=evaluation_dataset,
        baseline_normalized_corruption_error=ratio_map,
        mean_baseline_normalized_error=mean_ratio,
        baseline_relative_corruption_error=rel_map,
        mean_baseline_relative_error=mean_rel,
    )


def compute_official_imagenet_c_mce(
    model_errors_by_corruption: Mapping[str, Mapping[int, float]],
    *,
    model_clean_error: float | None = None,
    require_all_primary_corruptions: bool = True,
) -> ImageNetCMCEResult:
    """Compute official ImageNet-C AlexNet-normalized ``CE_c``, ``mCE``, and ``Relative mCE``.

    Enforces official Hendrycks & Dietterich (2019) primary evaluation corruptions and
    published AlexNet top-1 error denominators (``IMAGENET_C_ALEXNET_MEAN_ERRORS`` and clean
    top-1 error ``0.4355``). Validation corruptions such as ``speckle_noise`` are rejected.
    """
    from degradelab.benchmarks.imagenet_c import (
        IMAGENET_C_ALEXNET_CLEAN_ERROR,
        IMAGENET_C_ALEXNET_MEAN_ERRORS,
        IMAGENET_C_PRIMARY_CORRUPTIONS,
    )

    if not model_errors_by_corruption:
        raise EvaluationError("model_errors_by_corruption cannot be empty.")

    primary_set = set(IMAGENET_C_PRIMARY_CORRUPTIONS)
    non_primary = sorted(name for name in model_errors_by_corruption if name not in primary_set)
    if non_primary:
        raise EvaluationError(
            "Official ImageNet-C mCE only permits the 15 primary evaluation corruptions; "
            f"unexpected entry/entries (e.g. validation set): {non_primary}."
        )

    if require_all_primary_corruptions:
        missing = [
            name
            for name in IMAGENET_C_PRIMARY_CORRUPTIONS
            if name not in model_errors_by_corruption
        ]
        if missing:
            raise EvaluationError(
                "Official ImageNet-C mCE requires all 15 primary evaluation corruptions; "
                f"missing: {missing}."
            )

    baseline_clean = IMAGENET_C_ALEXNET_CLEAN_ERROR if model_clean_error is not None else None
    ratio_map, mean_ratio, rel_map, mean_rel = _compute_normalized_and_relative_maps(
        model_errors_by_corruption,
        IMAGENET_C_ALEXNET_MEAN_ERRORS,
        model_clean_error=model_clean_error,
        baseline_clean_error=baseline_clean,
    )
    return ImageNetCMCEResult(
        baseline_clean_error=IMAGENET_C_ALEXNET_CLEAN_ERROR,
        corruptions_evaluated=sorted(model_errors_by_corruption),
        corruption_errors=ratio_map,
        mce=mean_ratio,
        relative_corruption_errors=rel_map,
        relative_mce=mean_rel,
    )


def compute_corruption_error(
    model_errors_by_severity: Mapping[int, float],
    baseline_error: Mapping[int, float] | float,
    *,
    corruption_name: str = "corruption",
) -> float:
    """Legacy alias for :func:`compute_baseline_normalized_corruption_error`."""
    return compute_baseline_normalized_corruption_error(
        model_errors_by_severity,
        baseline_error,
        corruption_name=corruption_name,
    )


def compute_mean_corruption_error(
    model_errors_by_corruption: Mapping[str, Mapping[int, float]],
    baseline_errors_by_corruption: Mapping[str, Mapping[int, float] | float],
    *,
    baseline_name: str = "custom_baseline",
    model_clean_error: float | None = None,
    baseline_clean_error: float | None = None,
) -> MCEResult:
    """Legacy custom-baseline ratio helper; prefer explicit official/custom functions."""
    ratio_map, mean_ratio, rel_map, mean_rel = _compute_normalized_and_relative_maps(
        model_errors_by_corruption,
        baseline_errors_by_corruption,
        model_clean_error=model_clean_error,
        baseline_clean_error=baseline_clean_error,
    )
    return MCEResult(
        metric_scope="custom_baseline",
        is_official_imagenet_c_mce=False,
        baseline_name=baseline_name,
        corruption_errors=ratio_map,
        mce=mean_ratio,
        relative_corruption_errors=rel_map,
        relative_mce=mean_rel,
    )
