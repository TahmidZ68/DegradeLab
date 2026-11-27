"""Tests for explicit classification robustness metrics."""

from __future__ import annotations

import numpy as np
import pytest

from degradelab.core.base import EvaluationError
from degradelab.metrics import (
    absolute_accuracy_drop,
    accuracy_score,
    compute_classification_metrics,
    confusion_matrix,
    relative_accuracy_drop,
)


def test_metrics_manually_verified_example() -> None:
    # 3 classes: 0, 1, 2; 6 samples
    # CM:
    #   true 0: pred [0, 0, 1] -> TP=2, FN=1 (support=3)
    #   true 1: pred [1, 2]    -> TP=1, FN=1 (support=2)
    #   true 2: pred [2]       -> TP=1, FN=0 (support=1)
    y_true = [0, 0, 0, 1, 1, 2]
    y_pred = [0, 0, 1, 1, 2, 2]

    summary = compute_classification_metrics(
        y_true,
        y_pred,
        class_names=["cat", "dog", "bird"],
    )
    assert summary.num_samples == 6
    assert summary.num_classes == 3
    assert summary.accuracy == pytest.approx(4 / 6)
    assert summary.error_rate == pytest.approx(2 / 6)
    assert summary.confusion_matrix == [
        [2, 1, 0],
        [0, 1, 1],
        [0, 0, 1],
    ]

    # Class 0 ("cat"): TP=2, FP=0, FN=1 -> P=1.0, R=2/3, F1=0.8
    # Class 1 ("dog"): TP=1, FP=1, FN=1 -> P=0.5, R=0.5, F1=0.5
    # Class 2 ("bird"): TP=1, FP=1, FN=0 -> P=0.5, R=1.0, F1=2/3
    c0, c1, c2 = summary.per_class
    assert c0.precision == pytest.approx(1.0)
    assert c0.recall == pytest.approx(2 / 3)
    assert c0.f1 == pytest.approx(0.8)

    assert c1.precision == pytest.approx(0.5)
    assert c1.recall == pytest.approx(0.5)
    assert c1.f1 == pytest.approx(0.5)

    assert c2.precision == pytest.approx(0.5)
    assert c2.recall == pytest.approx(1.0)
    assert c2.f1 == pytest.approx(2 / 3)

    expected_macro_f1 = (0.8 + 0.5 + (2 / 3)) / 3.0
    expected_weighted_f1 = (3 * 0.8 + 2 * 0.5 + 1 * (2 / 3)) / 6.0
    assert summary.macro_f1 == pytest.approx(expected_macro_f1)
    assert summary.weighted_f1 == pytest.approx(expected_weighted_f1)


def test_metrics_perfect_and_completely_incorrect_predictions() -> None:
    y_true = [0, 1, 2, 0, 1, 2]
    perfect = compute_classification_metrics(y_true, y_true)
    assert perfect.accuracy == pytest.approx(1.0)
    assert perfect.error_rate == pytest.approx(0.0)
    assert perfect.macro_f1 == pytest.approx(1.0)
    assert perfect.weighted_f1 == pytest.approx(1.0)
    assert perfect.confusion_matrix == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]

    wrong_pred = [1, 2, 0, 1, 2, 0]
    wrong = compute_classification_metrics(y_true, wrong_pred)
    assert wrong.accuracy == pytest.approx(0.0)
    assert wrong.error_rate == pytest.approx(1.0)
    assert wrong.macro_f1 == pytest.approx(0.0)
    assert wrong.weighted_f1 == pytest.approx(0.0)
    assert np.trace(np.asarray(wrong.confusion_matrix)) == 0

    assert absolute_accuracy_drop(0.8, 0.5) == pytest.approx(0.3)
    assert relative_accuracy_drop(0.8, 0.5) == pytest.approx(0.375)
    assert relative_accuracy_drop(0.0, 0.0) is None


def test_metrics_class_imbalance() -> None:
    # 90 class 0 (all right), 5 class 1 (all wrong -> pred 0), 5 class 2 (all right)
    y_true = [0] * 90 + [1] * 5 + [2] * 5
    y_pred = [0] * 90 + [0] * 5 + [2] * 5

    summary = compute_classification_metrics(y_true, y_pred, num_classes=3)
    assert summary.accuracy == pytest.approx(0.95)
    # Class 0: TP=90, FP=5, FN=0 -> P=90/95, R=1.0, F1=180/185
    # Class 1: TP=0, FP=0, FN=5 -> P=0, R=0, F1=0
    # Class 2: TP=5, FP=0, FN=0 -> P=1.0, R=1.0, F1=1.0
    f1_0 = 180.0 / 185.0
    expected_macro_f1 = (f1_0 + 0.0 + 1.0) / 3.0
    expected_weighted_f1 = (90 * f1_0 + 5 * 0.0 + 5 * 1.0) / 100.0
    assert summary.macro_f1 == pytest.approx(expected_macro_f1)
    assert summary.weighted_f1 == pytest.approx(expected_weighted_f1)
    assert summary.macro_f1 < summary.weighted_f1


def test_metrics_invalid_inputs() -> None:
    with pytest.raises(EvaluationError, match="empty dataset"):
        accuracy_score([], [])
    with pytest.raises(EvaluationError, match="equal length"):
        accuracy_score([0, 1], [0])
    with pytest.raises(EvaluationError, match="non-negative"):
        confusion_matrix([-1, 0], [0, 0])
    with pytest.raises(EvaluationError, match="exceeds num_classes"):
        confusion_matrix([0, 2], [0, 1], num_classes=2)
    with pytest.raises(EvaluationError, match="integer class indices"):
        accuracy_score(np.array([0.0, 1.0]), np.array([0, 1]))
    with pytest.raises(EvaluationError, match="class_names length"):
        compute_classification_metrics([0, 1], [0, 1], class_names=["only_one"])
