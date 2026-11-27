"""DegradeLab: Controlled image degradation and computer vision robustness toolkit."""

from degradelab import corruptions
from degradelab.core.base import (
    BaseCorruption,
    CorruptionResult,
    DegradeLabError,
    DuplicateCorruptionError,
    EvaluationError,
    InvalidImageError,
    InvalidParameterError,
    InvalidSeverityError,
    OptionalDependencyError,
    PipelineExecutionError,
    ProfileValidationError,
    UnknownCorruptionError,
)
from degradelab.core.config import (
    ChoiceParamSpec,
    CorruptionInfo,
    CorruptionStepConfig,
    PipelineConfig,
    ProcessingMetadata,
    RandIntParamSpec,
    SeveritySpec,
    TransformationRecord,
    UniformParamSpec,
)
from degradelab.core.pipeline import DegradationPipeline
from degradelab.core.random import SeedManager, derive_seed, make_generator
from degradelab.core.registry import CorruptionRegistry, register_corruption, registry
from degradelab.profiles import DegradationProfile, list_profiles, load_profile
from degradelab.version import __version__

__all__ = [
    "BaseCorruption",
    "ChoiceParamSpec",
    "CorruptionInfo",
    "CorruptionRegistry",
    "CorruptionResult",
    "CorruptionStepConfig",
    "DegradationPipeline",
    "DegradationProfile",
    "DegradeLabError",
    "DuplicateCorruptionError",
    "EvaluationError",
    "InvalidImageError",
    "InvalidParameterError",
    "InvalidSeverityError",
    "OptionalDependencyError",
    "PipelineConfig",
    "PipelineExecutionError",
    "ProcessingMetadata",
    "ProfileValidationError",
    "RandIntParamSpec",
    "SeedManager",
    "SeveritySpec",
    "TransformationRecord",
    "UniformParamSpec",
    "UnknownCorruptionError",
    "__version__",
    "corruptions",
    "derive_seed",
    "list_profiles",
    "load_profile",
    "make_generator",
    "register_corruption",
    "registry",
]
