"""Modular object detector abstractions and Torchvision Faster R-CNN builder."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from degradelab.core.base import EvaluationError, OptionalDependencyError
from degradelab.detection.config import ModelConfig
from degradelab.integrations.pytorch import resolve_torch_device


def _import_torch() -> Any:
    try:
        import torch as torch_mod
    except ImportError as exc:
        raise OptionalDependencyError(
            "PyTorch is not installed. Install detection dependencies with: "
            'pip install "degradelab[detection]"'
        ) from exc
    return torch_mod


def _import_torchvision_detection() -> tuple[Any, Any]:
    _import_torch()
    try:
        from torchvision.models import detection as tv_detection
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    except ImportError as exc:
        raise OptionalDependencyError(
            "Torchvision detection models are not installed. Install detection dependencies with: "
            'pip install "degradelab[detection]"'
        ) from exc
    return tv_detection, FastRCNNPredictor


class BaseDetectorAdapter(ABC):
    """Modular detector interface designed to support future adaptation algorithms."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable detector identifier."""

    @property
    @abstractmethod
    def num_classes(self) -> int:
        """Total class count including background class ``0``."""

    @property
    @abstractmethod
    def device(self) -> Any:
        """PyTorch execution device."""

    @property
    @abstractmethod
    def module(self) -> Any:
        """Underlying ``torch.nn.Module``."""

    @abstractmethod
    def forward_losses(
        self,
        images: Sequence[Any],
        targets: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        """Run a training forward pass and return the detector loss dictionary."""

    @abstractmethod
    def predict(self, images: Sequence[Any]) -> list[dict[str, Any]]:
        """Run inference in ``eval()`` mode and return per-image detection dicts."""

    def state_dict(self) -> dict[str, Any]:
        """Return underlying module ``state_dict``."""
        result: dict[str, Any] = self.module.state_dict()
        return result

    def load_state_dict(self, state_dict: dict[str, Any], *, strict: bool = True) -> None:
        """Restore underlying module weights from ``state_dict``."""
        self.module.load_state_dict(state_dict, strict=strict)


class FasterRCNNDetector(BaseDetectorAdapter):
    """Torchvision Faster R-CNN adapter supporting training and evaluation."""

    def __init__(
        self,
        model: Any,
        *,
        num_classes: int,
        device: str = "auto",
        name: str = "fasterrcnn_resnet50_fpn_v2",
    ) -> None:
        torch_mod = _import_torch()
        if not isinstance(model, torch_mod.nn.Module):
            raise EvaluationError(
                f"Expected torch.nn.Module for FasterRCNNDetector, got {type(model).__name__}."
            )
        if num_classes < 2:
            raise EvaluationError(
                f"num_classes must be >= 2 (background + >=1 foreground class), got {num_classes}."
            )
        self._torch = torch_mod
        self._device = resolve_torch_device(device)
        self._num_classes = int(num_classes)
        self._name = name
        self._model = model.to(self._device)

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def num_classes(self) -> int:
        return self._num_classes

    @property
    def device(self) -> Any:
        return self._device

    @property
    def module(self) -> Any:
        return self._model

    def forward_losses(
        self,
        images: Sequence[Any],
        targets: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        self._model.train()
        device_images = [img.to(self._device) for img in images]
        device_targets = [
            {k: v.to(self._device) if hasattr(v, "to") else v for k, v in tgt.items()}
            for tgt in targets
        ]
        loss_dict: dict[str, Any] = self._model(device_images, device_targets)
        return loss_dict

    def predict(self, images: Sequence[Any]) -> list[dict[str, Any]]:
        self._model.eval()
        device_images = [img.to(self._device) for img in images]
        with self._torch.no_grad():
            outputs: list[dict[str, Any]] = self._model(device_images)
        return outputs


def build_faster_rcnn_detector(
    config: ModelConfig,
    *,
    num_classes: int,
    device: str = "auto",
) -> FasterRCNNDetector:
    """Instantiate Torchvision Faster R-CNN with COCO pretrained weights and head adaptation."""
    tv_detection, fast_rcnn_predictor = _import_torchvision_detection()

    resolved_classes = config.num_classes if config.num_classes is not None else num_classes
    if resolved_classes < 2:
        raise EvaluationError(
            f"Detector needs >= 2 classes (background + foreground), got {resolved_classes}."
        )

    if config.architecture == "fasterrcnn_resnet50_fpn_v2":
        weights = (
            tv_detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
            if config.pretrained
            else None
        )
        weights_backbone = (
            "DEFAULT" if (not config.pretrained and config.pretrained_backbone) else None
        )
        builder = tv_detection.fasterrcnn_resnet50_fpn_v2
    elif config.architecture == "fasterrcnn_resnet50_fpn":
        weights = (
            tv_detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1
            if config.pretrained
            else None
        )
        weights_backbone = (
            "DEFAULT" if (not config.pretrained and config.pretrained_backbone) else None
        )
        builder = tv_detection.fasterrcnn_resnet50_fpn
    else:
        raise EvaluationError(f"Unsupported Faster R-CNN architecture: {config.architecture!r}.")

    kwargs: dict[str, Any] = {
        "weights": weights,
        "weights_backbone": weights_backbone,
        "min_size": config.min_size,
        "max_size": config.max_size,
        "box_score_thresh": config.box_score_thresh,
        "box_nms_thresh": config.box_nms_thresh,
        "box_detections_per_img": config.box_detections_per_img,
    }
    if config.trainable_backbone_layers is not None:
        kwargs["trainable_backbone_layers"] = config.trainable_backbone_layers

    # When training from scratch (weights=None), pass num_classes directly if head is replaced below
    # or instantiate standard 91-class detector and replace FastRCNNPredictor consistently.
    model = builder(**kwargs)

    should_replace_head = not (
        config.pretrained and config.preserve_coco_head_if_compatible and resolved_classes == 91
    )
    if should_replace_head:
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = fast_rcnn_predictor(in_features, resolved_classes)

    return FasterRCNNDetector(
        model,
        num_classes=resolved_classes,
        device=device,
        name=config.architecture,
    )
