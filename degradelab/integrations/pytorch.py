"""Optional PyTorch and Torchvision integrations with lazy imports."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from degradelab.core.base import EvaluationError, OptionalDependencyError
from degradelab.core.pipeline import DegradationPipeline
from degradelab.evaluation.base import LabeledImageDataset, PreprocessingConfig, preprocess_image
from degradelab.evaluation.classification import (
    ClassificationModelAdapter,
    validate_classification_logits,
)

if TYPE_CHECKING:
    import torch


def _import_torch() -> Any:
    try:
        import torch as torch_mod
    except ImportError as exc:
        raise OptionalDependencyError(
            "PyTorch is not installed. Install optional PyTorch support with: "
            'pip install "degradelab[torch]"'
        ) from exc
    return torch_mod


def _import_torchvision_models() -> Any:
    _import_torch()
    try:
        from torchvision import models as tv_models
    except ImportError as exc:
        raise OptionalDependencyError(
            "Torchvision is not installed. Install optional PyTorch support with: "
            'pip install "degradelab[torch]"'
        ) from exc
    return tv_models


def resolve_torch_device(device: str = "auto") -> Any:
    """Resolve ``'auto'``, ``'cpu'``, or ``'cuda[:idx]'`` into a validated ``torch.device``."""
    torch_mod = _import_torch()
    normalized = device.strip().lower()
    if normalized == "auto":
        return torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
    if normalized.startswith("cuda") and not torch_mod.cuda.is_available():
        raise EvaluationError(
            f"Requested device '{device}', but CUDA is not available in this environment."
        )
    try:
        return torch_mod.device(device)
    except (RuntimeError, ValueError) as exc:
        raise EvaluationError(f"Invalid PyTorch device '{device}': {exc}") from exc


def _extract_logits_tensor(raw_output: Any, torch_mod: Any) -> Any:
    if isinstance(raw_output, torch_mod.Tensor):
        return raw_output
    if hasattr(raw_output, "logits") and isinstance(raw_output.logits, torch_mod.Tensor):
        return raw_output.logits
    if isinstance(raw_output, dict) and "logits" in raw_output:
        val = raw_output["logits"]
        if isinstance(val, torch_mod.Tensor):
            return val
    if isinstance(raw_output, (tuple, list)) and raw_output:
        first = raw_output[0]
        if isinstance(first, torch_mod.Tensor):
            return first
    raise EvaluationError(
        f"Incompatible PyTorch model output type '{type(raw_output).__name__}'. "
        "Expected a torch.Tensor of shape (batch_size, num_classes) or an object with '.logits'."
    )


class PyTorchClassificationAdapter(ClassificationModelAdapter):
    """Adapter running ``torch.nn.Module`` classification models in ``eval()`` + ``no_grad()``."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        num_classes: int,
        device: str = "auto",
        name: str | None = None,
    ) -> None:
        torch_mod = _import_torch()
        if not isinstance(model, torch_mod.nn.Module):
            raise EvaluationError(
                f"Expected a torch.nn.Module instance, got {type(model).__name__}."
            )
        if num_classes < 1:
            raise EvaluationError(f"num_classes must be >= 1, got {num_classes}.")

        self._torch = torch_mod
        self._device = resolve_torch_device(device)
        self._num_classes = int(num_classes)
        self._name = name or model.__class__.__name__
        self._model = model.to(self._device)
        self._model.eval()

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def num_classes(self) -> int:
        return self._num_classes

    @property
    def device(self) -> str:
        return str(self._device)

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        """Execute forward inference without gradient tracking on a ``float32`` batch."""
        torch_mod = self._torch
        self._model.eval()
        tensor = torch_mod.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(
            self._device
        )
        with torch_mod.no_grad():
            raw_out = self._model(tensor)
        logits_tensor = _extract_logits_tensor(raw_out, torch_mod)
        logits_np = logits_tensor.detach().cpu().numpy()
        return validate_classification_logits(
            logits_np,
            expected_batch_size=int(batch.shape[0]),
            expected_num_classes=self._num_classes,
        )


def load_torchvision_classifier(
    architecture: str,
    *,
    num_classes: int | None = None,
    weights: str | None = None,
    device: str = "auto",
) -> PyTorchClassificationAdapter:
    """Instantiate a Torchvision classification model wrapped in ``PyTorchClassificationAdapter``.

    By default ``weights=None`` avoids unexpected network downloads unless weights
    are explicitly requested.
    """
    tv_models = _import_torchvision_models()
    try:
        kwargs: dict[str, Any] = {"weights": weights}
        if num_classes is not None and weights is None:
            kwargs["num_classes"] = num_classes
        model = tv_models.get_model(architecture, **kwargs)
    except Exception as exc:
        raise EvaluationError(
            f"Failed to load torchvision model '{architecture}': {exc}"
        ) from exc

    inferred_classes = num_classes if num_classes is not None else 1000
    return PyTorchClassificationAdapter(
        model,
        num_classes=inferred_classes,
        device=device,
        name=f"torchvision:{architecture}",
    )


def create_torch_dataset(
    root_dir: str | Path,
    *,
    pipeline: DegradationPipeline | None = None,
    seed: int = 42,
    preprocessing: PreprocessingConfig | None = None,
    class_names: list[str] | None = None,
    transform: Callable[[np.ndarray], Any] | None = None,
) -> Any:
    """Create a PyTorch ``Dataset`` yielding ``(tensor_or_image, label_index)`` pairs.

    Requires PyTorch; raises ``OptionalDependencyError`` if ``torch`` is missing.
    """
    torch_mod = _import_torch()
    base_dataset = LabeledImageDataset(root_dir, class_names=class_names)
    prep_cfg = preprocessing or PreprocessingConfig()

    def _init(self: Any) -> None:
        self.base = base_dataset
        self.pipeline = pipeline
        self.seed = seed
        self.preprocessing = prep_cfg
        self.transform = transform

    def _len(self: Any) -> int:
        return len(self.base)

    def _getitem(self: Any, index: int) -> tuple[Any, int]:
        sample = self.base.samples[index]
        img = self.base.load_sample_image(sample)
        if self.pipeline is not None:
            img = self.pipeline.apply(img, seed=self.seed, image_id=sample.image_id)
        if self.transform is not None:
            return self.transform(img), sample.label_index
        arr = preprocess_image(img, self.preprocessing)
        return torch_mod.from_numpy(arr), sample.label_index

    dataset_cls = type(
        "_DegradeLabTorchDataset",
        (torch_mod.utils.data.Dataset,),
        {
            "__init__": _init,
            "__len__": _len,
            "__getitem__": _getitem,
            "classes": property(lambda self: self.base.class_names),
        },
    )
    return dataset_cls()
