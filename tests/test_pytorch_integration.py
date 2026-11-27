"""Tests for optional PyTorch integration and lazy dependency handling."""

from __future__ import annotations

import builtins
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from degradelab import EvaluationError, OptionalDependencyError
from degradelab.evaluation import (
    ClassificationExperimentConfig,
    EvaluationRunner,
    PreprocessingConfig,
)
from degradelab.integrations.pytorch import (
    PyTorchClassificationAdapter,
    create_torch_dataset,
    load_torchvision_classifier,
    resolve_torch_device,
)
from degradelab.utils.io import save_image


def test_missing_torch_raises_optional_dependency_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _block_torch(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch" or name.startswith("torch."):
            raise ImportError("Simulated missing torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_torch)

    with pytest.raises(OptionalDependencyError, match='degradelab\\[torch\\]'):
        resolve_torch_device("cpu")

    invalid_model: Any = object()
    with pytest.raises(OptionalDependencyError, match='degradelab\\[torch\\]'):
        PyTorchClassificationAdapter(invalid_model, num_classes=2)

    with pytest.raises(OptionalDependencyError, match='degradelab\\[torch\\]'):
        load_torchvision_classifier("resnet18")

    with pytest.raises(OptionalDependencyError, match='degradelab\\[torch\\]'):
        create_torch_dataset(".")


def test_pytorch_cpu_evaluation_and_dataset_adapter(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import torch

    # Build a tiny deterministic Sequential nn.Module without subclassing Any under no-torch mypy
    linear_layer = torch.nn.Linear(3, 2)
    with torch.no_grad():
        linear_layer.weight.copy_(
            torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]], dtype=torch.float32) / 3.0
        )
        linear_layer.bias.copy_(torch.tensor([-0.5, 0.5], dtype=torch.float32))

    net = torch.nn.Sequential(
        torch.nn.Dropout(p=0.5),
        torch.nn.AdaptiveAvgPool2d((1, 1)),
        torch.nn.Flatten(),
        linear_layer,
    )

    hook_calls = 0

    def _assert_eval_and_no_grad(module: Any, _inputs: Any, _output: Any) -> None:
        nonlocal hook_calls
        hook_calls += 1
        assert not module.training, "Model must be in eval() mode during evaluation"
        assert not torch.is_grad_enabled(), "Evaluation must disable gradient tracking"

    net.register_forward_hook(_assert_eval_and_no_grad)

    ds_dir = tmp_path / "ds"
    for i in range(2):
        save_image(np.full((16, 16, 3), 230, dtype=np.uint8), ds_dir / "bright" / f"b{i}.png")
        save_image(np.full((16, 16, 3), 25, dtype=np.uint8), ds_dir / "dark" / f"d{i}.png")

    net.train()  # Explicitly start in training mode; adapter must switch to eval()
    adapter = PyTorchClassificationAdapter(net, num_classes=2, device="cpu", name="brightness_net")

    cfg = ClassificationExperimentConfig(
        dataset_dir=ds_dir,
        output_dir=tmp_path / "torch_eval",
        device="cpu",
        batch_size=2,
        preprocessing=PreprocessingConfig(target_size=(16, 16), channel_order="CHW"),
        corruptions=["low_light"],
        severities=[5],
    )
    report = EvaluationRunner(cfg, adapter).run()
    assert hook_calls >= 2
    assert report.model_name == "brightness_net"
    assert report.device == "cpu"
    assert report.clean_baseline.metrics is not None
    assert report.clean_baseline.metrics.accuracy == pytest.approx(1.0)
    assert report.conditions[0].metrics is not None
    assert report.conditions[0].metrics.accuracy < 1.0

    # Incompatible output tensor shape raises EvaluationError
    bad_net = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(3 * 16 * 16, 4),
    )

    bad_adapter = PyTorchClassificationAdapter(bad_net, num_classes=2, device="cpu")
    with pytest.raises(EvaluationError, match="does not match dataset num_classes"):
        bad_adapter.predict_batch(np.zeros((2, 3, 16, 16), dtype=np.float32))

    # DegradeLab PyTorch Dataset integration
    torch_ds = create_torch_dataset(
        ds_dir,
        preprocessing=PreprocessingConfig(target_size=(16, 16), channel_order="CHW"),
    )
    assert len(torch_ds) == 4
    assert torch_ds.classes == ["bright", "dark"]
    sample_tensor, label_idx = torch_ds[0]
    assert tuple(sample_tensor.shape) == (3, 16, 16)
    assert label_idx in (0, 1)
