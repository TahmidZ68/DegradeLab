"""Modular object detection baseline built on Torchvision Faster R-CNN and DegradeLab."""

from degradelab.detection.config import (
    DatasetConfig,
    DegradationConfig,
    DetectionExperimentConfig,
    ModelConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
    TransformConfig,
    load_detection_config,
    save_detection_config,
)
from degradelab.detection.dataset import (
    CategoryMapping,
    CocoDetectionDataset,
    build_default_transforms,
    create_synthetic_coco_dataset,
    detection_collate_fn,
)
from degradelab.detection.engine import (
    build_optimizer,
    build_scheduler,
    evaluate_detector,
    load_checkpoint,
    run_detection_baseline,
    save_checkpoint,
    train_one_epoch,
)
from degradelab.detection.metrics import (
    CocoDetectionMetrics,
    evaluate_coco_detections,
    predictions_to_coco_results,
)
from degradelab.detection.models import (
    BaseDetectorAdapter,
    FasterRCNNDetector,
    build_faster_rcnn_detector,
)
from degradelab.detection.seed import (
    make_torch_generator,
    seed_worker,
    set_global_seed,
)
from degradelab.detection.transforms import (
    ComposeDetectionTransforms,
    PhotometricDegradationTransform,
    RandomHorizontalFlipDetection,
    ResizeDetection,
    ToTensorFloat32,
    assert_valid_boxes,
    validate_and_sanitize_boxes,
    validate_photometric_pipeline,
)

__all__ = [
    "BaseDetectorAdapter",
    "CategoryMapping",
    "CocoDetectionDataset",
    "CocoDetectionMetrics",
    "ComposeDetectionTransforms",
    "DatasetConfig",
    "DegradationConfig",
    "DetectionExperimentConfig",
    "FasterRCNNDetector",
    "ModelConfig",
    "OptimizerConfig",
    "PhotometricDegradationTransform",
    "RandomHorizontalFlipDetection",
    "ResizeDetection",
    "SchedulerConfig",
    "ToTensorFloat32",
    "TrainingConfig",
    "TransformConfig",
    "assert_valid_boxes",
    "build_default_transforms",
    "build_faster_rcnn_detector",
    "build_optimizer",
    "build_scheduler",
    "create_synthetic_coco_dataset",
    "detection_collate_fn",
    "evaluate_coco_detections",
    "evaluate_detector",
    "load_checkpoint",
    "load_detection_config",
    "make_torch_generator",
    "predictions_to_coco_results",
    "run_detection_baseline",
    "save_checkpoint",
    "save_detection_config",
    "seed_worker",
    "set_global_seed",
    "train_one_epoch",
    "validate_and_sanitize_boxes",
    "validate_photometric_pipeline",
]
