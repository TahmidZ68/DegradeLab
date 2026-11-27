"""Classification model adapters and evaluator implementation."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from degradelab.core.base import EvaluationError
from degradelab.core.pipeline import DegradationPipeline
from degradelab.evaluation.base import (
    BaseEvaluator,
    BaseModelAdapter,
    LabeledSample,
    PreprocessingConfig,
    TaskType,
    preprocess_image,
)
from degradelab.metrics.classification import (
    ClassificationMetricsSummary,
    compute_classification_metrics,
)
from degradelab.utils.io import load_image


@dataclass(frozen=True)
class ClassificationEvaluationOutput:
    """Detailed output from evaluating a classification model on one condition."""

    metrics: ClassificationMetricsSummary
    image_ids: list[str]
    y_true: list[int]
    y_pred: list[int]


class ClassificationModelAdapter(BaseModelAdapter):
    """Abstract adapter for image classification models returning class scores/logits."""

    task_type: TaskType = "classification"

    @property
    @abstractmethod
    def num_classes(self) -> int:
        """Expected number of output classes."""

    @property
    def device(self) -> str:
        """Execution device string (e.g. ``'cpu'`` or ``'cuda:0'``)."""
        return "cpu"

    @abstractmethod
    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        """Run inference on a ``float32`` batch and return ``(B, num_classes)`` scores."""


class CallableClassificationAdapter(ClassificationModelAdapter):
    """Lightweight classification adapter wrapping a Python/NumPy callable."""

    def __init__(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        *,
        num_classes: int,
        name: str = "callable_classifier",
        device: str = "cpu",
    ) -> None:
        if num_classes < 1:
            raise EvaluationError(f"num_classes must be >= 1, got {num_classes}.")
        self._predict_fn = predict_fn
        self._num_classes = int(num_classes)
        self._name = name
        self._device = device

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def num_classes(self) -> int:
        return self._num_classes

    @property
    def device(self) -> str:
        return self._device

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        outputs = np.asarray(self._predict_fn(batch), dtype=np.float32)
        return validate_classification_logits(
            outputs,
            expected_batch_size=int(batch.shape[0]),
            expected_num_classes=self._num_classes,
        )


def validate_classification_logits(
    outputs: np.ndarray,
    *,
    expected_batch_size: int,
    expected_num_classes: int,
) -> np.ndarray:
    """Validate batch classification logits/probabilities shape and finiteness."""
    arr = np.asarray(outputs, dtype=np.float32)
    if arr.ndim != 2:
        raise EvaluationError(
            f"Model output must be 2D (batch_size, num_classes), got shape {arr.shape}."
        )
    if arr.shape[0] != expected_batch_size:
        raise EvaluationError(
            f"Model output batch dimension {arr.shape[0]} does not match "
            f"input batch size {expected_batch_size}."
        )
    if arr.shape[1] != expected_num_classes:
        raise EvaluationError(
            f"Model output class dimension {arr.shape[1]} does not match "
            f"dataset num_classes {expected_num_classes}."
        )
    if not np.all(np.isfinite(arr)):
        raise EvaluationError("Model output contains NaN or Inf values.")
    return arr


class ClassificationEvaluator(BaseEvaluator):
    """Evaluator for image classification robustness across clean and degraded conditions."""

    task_type: TaskType = "classification"

    def __init__(
        self,
        *,
        preprocessing: PreprocessingConfig | None = None,
        batch_size: int = 32,
    ) -> None:
        if isinstance(batch_size, bool) or batch_size < 1:
            raise EvaluationError(f"batch_size must be an integer >= 1, got {batch_size!r}.")
        self.preprocessing = preprocessing or PreprocessingConfig()
        self.batch_size = int(batch_size)

    def evaluate(
        self,
        samples: Sequence[LabeledSample],
        model: BaseModelAdapter,
        *,
        class_names: Sequence[str],
        transform_fn: DegradationPipeline | None = None,
        seed: int | None = None,
    ) -> ClassificationEvaluationOutput:
        """Evaluate ``model`` over ``samples`` using shared preprocessing."""
        if not isinstance(model, ClassificationModelAdapter):
            raise EvaluationError(
                f"ClassificationEvaluator requires a ClassificationModelAdapter, "
                f"got {type(model).__name__}."
            )
        if not samples:
            raise EvaluationError("Cannot evaluate on an empty sample list.")
        if model.num_classes != len(class_names):
            raise EvaluationError(
                f"Model num_classes ({model.num_classes}) does not match "
                f"dataset class_names count ({len(class_names)})."
            )

        all_image_ids: list[str] = []
        all_y_true: list[int] = []
        all_y_pred: list[int] = []

        for start in range(0, len(samples), self.batch_size):
            chunk = samples[start : start + self.batch_size]
            batch_tensors: list[np.ndarray] = []
            for sample in chunk:
                img = load_image(sample.path, mode="preserve")
                if transform_fn is not None:
                    img = transform_fn.apply(img, seed=seed, image_id=sample.image_id)
                preprocessed = preprocess_image(img, self.preprocessing)
                batch_tensors.append(preprocessed)
                all_image_ids.append(sample.image_id)
                all_y_true.append(sample.label_index)

            batch_array = np.stack(batch_tensors, axis=0)
            logits = model.predict_batch(batch_array)
            validated = validate_classification_logits(
                logits,
                expected_batch_size=len(chunk),
                expected_num_classes=len(class_names),
            )
            preds = np.argmax(validated, axis=1)
            all_y_pred.extend(int(idx) for idx in preds.tolist())

        metrics = compute_classification_metrics(
            all_y_true,
            all_y_pred,
            class_names=class_names,
            num_classes=len(class_names),
        )
        return ClassificationEvaluationOutput(
            metrics=metrics,
            image_ids=all_image_ids,
            y_true=all_y_true,
            y_pred=all_y_pred,
        )
