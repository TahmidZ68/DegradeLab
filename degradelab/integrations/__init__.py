"""Optional third-party ML framework integrations."""

from degradelab.integrations.pytorch import (
    PyTorchClassificationAdapter,
    create_torch_dataset,
    load_torchvision_classifier,
    resolve_torch_device,
)

__all__ = [
    "PyTorchClassificationAdapter",
    "create_torch_dataset",
    "load_torchvision_classifier",
    "resolve_torch_device",
]
