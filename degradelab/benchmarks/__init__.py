"""Benchmark reference implementations, compatibility audit, and validation."""

from degradelab.benchmarks.audit import (
    COMPATIBILITY_MATRIX,
    CompatibilityEntry,
    CompatibilityStatus,
    get_compatibility_matrix,
)
from degradelab.benchmarks.cifar_c import cifar_c_registry
from degradelab.benchmarks.imagenet_c import (
    IMAGENET_C_ALEXNET_CLEAN_ERROR,
    IMAGENET_C_ALEXNET_MEAN_ERRORS,
    IMAGENET_C_PRIMARY_CORRUPTIONS,
    IMAGENET_C_VALIDATION_CORRUPTIONS,
    imagenet_c_registry,
)
from degradelab.benchmarks.validation import (
    NumericalDiffMetrics,
    ReferenceComparisonRecord,
    StochasticValidationRecord,
    ValidationCoverageCategory,
    ValidationCoverageEntry,
    build_controlled_test_images,
    compute_numerical_diff,
    get_validation_coverage_report,
    run_reference_validation_suite,
    run_stochastic_validation_suite,
)

__all__ = [
    "COMPATIBILITY_MATRIX",
    "IMAGENET_C_ALEXNET_CLEAN_ERROR",
    "IMAGENET_C_ALEXNET_MEAN_ERRORS",
    "IMAGENET_C_PRIMARY_CORRUPTIONS",
    "IMAGENET_C_VALIDATION_CORRUPTIONS",
    "CompatibilityEntry",
    "CompatibilityStatus",
    "NumericalDiffMetrics",
    "ReferenceComparisonRecord",
    "StochasticValidationRecord",
    "ValidationCoverageCategory",
    "ValidationCoverageEntry",
    "build_controlled_test_images",
    "cifar_c_registry",
    "compute_numerical_diff",
    "get_compatibility_matrix",
    "get_validation_coverage_report",
    "imagenet_c_registry",
    "run_reference_validation_suite",
    "run_stochastic_validation_suite",
]
