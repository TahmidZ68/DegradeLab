"""Modular robustness evaluation framework."""

from degradelab.evaluation.base import (
    BaseEvaluator,
    BaseModelAdapter,
    LabeledImageDataset,
    LabeledSample,
    PreprocessingConfig,
    TaskType,
    preprocess_image,
)
from degradelab.evaluation.classification import (
    CallableClassificationAdapter,
    ClassificationEvaluationOutput,
    ClassificationEvaluator,
    ClassificationModelAdapter,
    validate_classification_logits,
)
from degradelab.evaluation.config import (
    ClassificationExperimentConfig,
    PreDegradedDatasetSpec,
)
from degradelab.evaluation.report import (
    ConditionEvaluationResult,
    EvaluationReport,
    save_csv_tables,
)
from degradelab.evaluation.runner import EvaluationRunner

__all__ = [
    "BaseEvaluator",
    "BaseModelAdapter",
    "CallableClassificationAdapter",
    "ClassificationEvaluationOutput",
    "ClassificationEvaluator",
    "ClassificationExperimentConfig",
    "ClassificationModelAdapter",
    "ConditionEvaluationResult",
    "EvaluationReport",
    "EvaluationRunner",
    "LabeledImageDataset",
    "LabeledSample",
    "PreDegradedDatasetSpec",
    "PreprocessingConfig",
    "TaskType",
    "preprocess_image",
    "save_csv_tables",
    "validate_classification_logits",
]
