"""Training, validation, checkpointing, and logging engine for object detection."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from degradelab.core.base import EvaluationError, OptionalDependencyError
from degradelab.core.pipeline import DegradationPipeline
from degradelab.detection.config import (
    DetectionExperimentConfig,
    OptimizerConfig,
    SchedulerConfig,
    save_detection_config,
)
from degradelab.detection.dataset import (
    CategoryMapping,
    CocoDetectionDataset,
    build_default_transforms,
    detection_collate_fn,
)
from degradelab.detection.metrics import CocoDetectionMetrics, evaluate_coco_detections
from degradelab.detection.models import BaseDetectorAdapter, build_faster_rcnn_detector
from degradelab.detection.seed import make_torch_generator, seed_worker, set_global_seed
from degradelab.utils.logging import get_logger
from degradelab.utils.metadata import atomic_write_text, utc_timestamp_iso
from degradelab.version import __version__

logger = get_logger("degradelab.detection")


def _import_torch() -> Any:
    try:
        import torch as torch_mod
    except ImportError as exc:
        raise OptionalDependencyError(
            "PyTorch is not installed. Install detection dependencies with: "
            'pip install "degradelab[detection]"'
        ) from exc
    return torch_mod


def build_optimizer(model: BaseDetectorAdapter, config: OptimizerConfig) -> Any:
    """Build SGD or AdamW optimizer over trainable detector parameters."""
    torch_mod = _import_torch()
    params = [p for p in model.module.parameters() if p.requires_grad]
    if not params:
        raise EvaluationError("Detector has no trainable parameters.")

    if config.name == "sgd":
        return torch_mod.optim.SGD(
            params,
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    if config.name == "adamw":
        return torch_mod.optim.AdamW(
            params,
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
    raise EvaluationError(f"Unsupported optimizer '{config.name}'.")


def build_scheduler(
    optimizer: Any,
    config: SchedulerConfig,
    *,
    epochs: int,
) -> Any | None:
    """Build epoch-level learning-rate scheduler."""
    torch_mod = _import_torch()
    if config.name == "none":
        return None
    if config.name == "step_lr":
        return torch_mod.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.step_size,
            gamma=config.gamma,
        )
    if config.name == "cosine":
        return torch_mod.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs),
        )
    raise EvaluationError(f"Unsupported scheduler '{config.name}'.")


def _capture_rng_state(torch_mod: Any) -> dict[str, Any]:
    cuda_states = (
        torch_mod.cuda.get_rng_state_all() if torch_mod.cuda.is_available() else None
    )
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch_mod.get_rng_state(),
        "cuda": cuda_states,
    }


def _normalize_cpu_rng_tensor(torch_mod: Any, state: Any) -> Any:
    if hasattr(state, "detach"):
        return state.detach().to(device="cpu", dtype=torch_mod.uint8)
    return state


def _restore_rng_state(torch_mod: Any, rng_state: Mapping[str, Any] | None) -> None:
    if not rng_state:
        return
    if rng_state.get("python") is not None:
        random.setstate(rng_state["python"])
    if rng_state.get("numpy") is not None:
        np.random.set_state(rng_state["numpy"])
    if rng_state.get("torch") is not None:
        torch_mod.set_rng_state(_normalize_cpu_rng_tensor(torch_mod, rng_state["torch"]))
    if rng_state.get("cuda") is not None and torch_mod.cuda.is_available():
        cuda_states = [
            _normalize_cpu_rng_tensor(torch_mod, state) for state in rng_state["cuda"]
        ]
        device_count = int(torch_mod.cuda.device_count())
        if len(cuda_states) == device_count:
            torch_mod.cuda.set_rng_state_all(cuda_states)
        else:
            for dev_idx, state in enumerate(cuda_states[:device_count]):
                torch_mod.cuda.set_rng_state(state, device=dev_idx)


def save_checkpoint(
    path: str | Path,
    *,
    detector: BaseDetectorAdapter,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    epoch: int = 0,
    metrics: CocoDetectionMetrics | None = None,
    best_metric_value: float | None = None,
    category_mapping: CategoryMapping | None = None,
    config: DetectionExperimentConfig | None = None,
) -> Path:
    """Save detector checkpoint atomically via temporary file replacement."""
    torch_mod = _import_torch()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "library_version": __version__,
        "saved_at_utc": utc_timestamp_iso(),
        "epoch": int(epoch),
        "model_name": detector.model_name,
        "num_classes": detector.num_classes,
        "model_state_dict": detector.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "metrics": metrics.model_dump(mode="json") if metrics is not None else None,
        "best_metric_value": best_metric_value,
        "rng_state": _capture_rng_state(torch_mod),
        "category_mapping": asdict(category_mapping) if category_mapping is not None else None,
        "experiment_config": config.model_dump(mode="json") if config is not None else None,
    }
    tmp_path = out_path.with_name(f".{out_path.stem}_tmp{out_path.suffix}")
    try:
        torch_mod.save(payload, tmp_path)
        tmp_path.replace(out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def load_checkpoint(
    path: str | Path,
    *,
    detector: BaseDetectorAdapter,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    strict: bool = True,
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load model, optimizer, scheduler, and RNG state from a saved checkpoint."""
    torch_mod = _import_torch()
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Detection checkpoint not found: {ckpt_path}")

    checkpoint: dict[str, Any] = torch_mod.load(
        ckpt_path,
        map_location="cpu",
        weights_only=False,
    )
    detector.load_state_dict(checkpoint["model_state_dict"], strict=strict)
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if restore_rng and checkpoint.get("rng_state") is not None:
        _restore_rng_state(torch_mod, checkpoint["rng_state"])
    return checkpoint


def train_one_epoch(
    detector: BaseDetectorAdapter,
    dataloader: Any,
    optimizer: Any,
    *,
    epoch: int,
    grad_clip_norm: float | None = 10.0,
    use_amp: bool = False,
    log_every_n_steps: int = 10,
    warmup_iters: int = 0,
    warmup_factor: float = 0.001,
) -> dict[str, float]:
    """Execute one training epoch and return averaged loss metrics."""
    torch_mod = _import_torch()
    detector.module.train()

    amp_enabled = bool(use_amp and str(detector.device).startswith("cuda"))
    scaler = torch_mod.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

    warmup_scheduler = None
    if epoch == 0 and warmup_iters > 0 and len(dataloader) > 0:
        actual_iters = min(warmup_iters, len(dataloader) - 1)
        if actual_iters > 0:
            warmup_scheduler = torch_mod.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=warmup_factor,
                total_iters=actual_iters,
            )

    running_totals: dict[str, float] = {}
    num_steps = 0
    start_ns = time.perf_counter_ns()

    for step_idx, (images, targets) in enumerate(dataloader, start=1):
        optimizer.zero_grad(set_to_none=True)

        with torch_mod.autocast(
            device_type="cuda" if str(detector.device).startswith("cuda") else "cpu",
            enabled=amp_enabled,
        ):
            loss_dict = detector.forward_losses(images, targets)
            total_loss = sum(loss for loss in loss_dict.values())

        loss_val = float(total_loss.detach().cpu().item())
        if not math.isfinite(loss_val):
            raise EvaluationError(
                f"Non-finite training loss ({loss_val}) at epoch {epoch}, step {step_idx}."
            )

        if scaler is not None:
            scaler.scale(total_loss).backward()
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch_mod.nn.utils.clip_grad_norm_(detector.module.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            if grad_clip_norm is not None:
                torch_mod.nn.utils.clip_grad_norm_(detector.module.parameters(), grad_clip_norm)
            optimizer.step()

        if warmup_scheduler is not None:
            warmup_scheduler.step()

        num_steps += 1
        running_totals["total_loss"] = running_totals.get("total_loss", 0.0) + loss_val
        for k, v in loss_dict.items():
            running_totals[k] = running_totals.get(k, 0.0) + float(v.detach().cpu().item())

        if step_idx % log_every_n_steps == 0 or step_idx == len(dataloader):
            lr_now = float(optimizer.param_groups[0]["lr"])
            logger.info(
                "Epoch %d | Step %d/%d | loss=%.4f | lr=%.6f",
                epoch + 1,
                step_idx,
                len(dataloader),
                loss_val,
                lr_now,
            )

    if num_steps == 0:
        raise EvaluationError("Training DataLoader yielded 0 batches.")

    averaged = {k: v / num_steps for k, v in sorted(running_totals.items())}
    averaged["lr"] = float(optimizer.param_groups[0]["lr"])
    averaged["duration_sec"] = (time.perf_counter_ns() - start_ns) / 1_000_000_000.0
    return averaged


def evaluate_detector(
    detector: BaseDetectorAdapter,
    dataloader: Any,
    *,
    ground_truth: str | Path | dict[str, Any],
    category_mapping: CategoryMapping | None = None,
    image_ids: Sequence[int] | None = None,
) -> tuple[CocoDetectionMetrics, list[dict[str, Any]]]:
    """Run inference over ``dataloader`` and compute official COCO AP/AP50/AP75 metrics."""
    detector.module.eval()
    collected_predictions: list[dict[str, Any]] = []

    for images, targets in dataloader:
        outputs = detector.predict(images)
        for target, output in zip(targets, outputs, strict=True):
            raw_img_id = target["image_id"]
            img_id = int(raw_img_id.item()) if hasattr(raw_img_id, "item") else int(raw_img_id)
            collected_predictions.append(
                {
                    "image_id": img_id,
                    "boxes": output["boxes"].detach().cpu(),
                    "scores": output["scores"].detach().cpu(),
                    "labels": output["labels"].detach().cpu(),
                }
            )

    metrics = evaluate_coco_detections(
        ground_truth,
        collected_predictions,
        category_mapping=category_mapping,
        image_ids=image_ids,
    )
    return metrics, collected_predictions


def _build_degradation_pipeline(
    config: DetectionExperimentConfig,
) -> DegradationPipeline | None:
    deg_cfg = config.degradation
    if not deg_cfg.enabled:
        return None
    deg_seed = config.seed + deg_cfg.seed_offset
    if deg_cfg.profile is not None:
        return DegradationPipeline(profile=deg_cfg.profile, seed=deg_seed)
    return DegradationPipeline(
        steps=deg_cfg.steps,
        seed=deg_seed,
        name=f"{config.experiment_name}_photometric_degradation",
    )


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def run_detection_baseline(
    config: DetectionExperimentConfig,
    *,
    eval_only: bool = False,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run reproducible Faster R-CNN baseline training, validation, and artifact logging."""
    torch_mod = _import_torch()
    set_global_seed(config.seed, deterministic=config.deterministic)

    out_dir = Path(config.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    resume_target = checkpoint_path or config.training.resume_from
    log_path = out_dir / "train_log.jsonl"
    if log_path.exists() and config.overwrite and not eval_only and resume_target is None:
        log_path.unlink()

    save_detection_config(config, out_dir / "resolved_config.yaml", overwrite=True)

    degradation_pipeline = _build_degradation_pipeline(config)
    train_deg = degradation_pipeline if (config.degradation.apply_to_train) else None
    val_deg = degradation_pipeline if (config.degradation.apply_to_val) else None

    val_transforms = build_default_transforms(
        train=False,
        resize_to=config.transforms.resize_to,
    )
    val_dataset = CocoDetectionDataset(
        config.dataset.val_images_dir,
        config.dataset.val_annotations,
        transforms=val_transforms,
        degradation_pipeline=val_deg,
        degradation_seed=config.seed + config.degradation.seed_offset,
        allow_geometric_degradations=config.transforms.allow_geometric_degradations,
        include_crowd=config.dataset.include_crowd,
        min_box_area=config.dataset.min_box_area,
        filter_empty_targets=False,
    )

    train_transforms = build_default_transforms(
        train=True,
        horizontal_flip_prob=config.transforms.horizontal_flip_prob,
        resize_to=config.transforms.resize_to,
    )
    train_dataset = CocoDetectionDataset(
        config.dataset.train_images_dir,
        config.dataset.train_annotations,
        transforms=train_transforms,
        degradation_pipeline=train_deg,
        degradation_seed=config.seed + config.degradation.seed_offset,
        allow_geometric_degradations=config.transforms.allow_geometric_degradations,
        include_crowd=config.dataset.include_crowd,
        min_box_area=config.dataset.min_box_area,
        filter_empty_targets=True,
        category_mapping=val_dataset.category_mapping,
    )

    val_loader = torch_mod.utils.data.DataLoader(
        val_dataset,
        batch_size=config.training.eval_batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        collate_fn=detection_collate_fn,
        worker_init_fn=seed_worker,
    )
    train_loader = torch_mod.utils.data.DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        collate_fn=detection_collate_fn,
        worker_init_fn=seed_worker,
        generator=make_torch_generator(config.seed),
    )

    detector = build_faster_rcnn_detector(
        config.model,
        num_classes=val_dataset.num_classes,
        device=config.device,
    )
    optimizer = build_optimizer(detector, config.optimizer)
    scheduler = build_scheduler(optimizer, config.scheduler, epochs=config.training.epochs)

    start_epoch = 0
    best_metric_val = -1.0
    latest_metrics: CocoDetectionMetrics | None = None
    metric_key = config.training.save_best_metric.lower()
    if resume_target is not None:
        ckpt = load_checkpoint(
            resume_target,
            detector=detector,
            optimizer=None if eval_only else optimizer,
            scheduler=None if eval_only else scheduler,
            restore_rng=not eval_only,
        )
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        if ckpt.get("best_metric_value") is not None:
            best_metric_val = float(ckpt["best_metric_value"])
        elif (ckpt_dir / "best.pt").exists():
            best_raw: dict[str, Any] = torch_mod.load(
                ckpt_dir / "best.pt", map_location="cpu", weights_only=False
            )
            best_metrics_raw = best_raw.get("metrics") or {}
            if metric_key in best_metrics_raw and best_metrics_raw[metric_key] is not None:
                best_metric_val = float(best_metrics_raw[metric_key])
        if ckpt.get("metrics") is not None:
            latest_metrics = CocoDetectionMetrics.model_validate(ckpt["metrics"])

    val_img_ids = [s["image_id"] for s in val_dataset.samples]
    epoch_history: list[dict[str, Any]] = []

    if eval_only:
        metrics, _ = evaluate_detector(
            detector,
            val_loader,
            ground_truth=val_dataset.raw_coco,
            category_mapping=val_dataset.category_mapping,
            image_ids=val_img_ids,
        )
        latest_metrics = metrics
        eval_record: dict[str, Any] = {
            "mode": "eval_only",
            "timestamp_utc": utc_timestamp_iso(),
            "val_metrics": metrics.model_dump(mode="json"),
        }
        _append_jsonl(log_path, eval_record)
        epoch_history.append(eval_record)
    else:
        for epoch in range(start_epoch, config.training.epochs):
            train_stats = train_one_epoch(
                detector,
                train_loader,
                optimizer,
                epoch=epoch,
                grad_clip_norm=config.training.grad_clip_norm,
                use_amp=config.training.use_amp,
                log_every_n_steps=config.training.log_every_n_steps,
                warmup_iters=config.scheduler.warmup_iters,
                warmup_factor=config.scheduler.warmup_factor,
            )
            if scheduler is not None:
                scheduler.step()

            should_eval = (
                (epoch + 1) % config.training.eval_every_n_epochs == 0
                or (epoch + 1) == config.training.epochs
            )
            val_metrics: CocoDetectionMetrics | None = None
            if should_eval:
                val_metrics, _ = evaluate_detector(
                    detector,
                    val_loader,
                    ground_truth=val_dataset.raw_coco,
                    category_mapping=val_dataset.category_mapping,
                    image_ids=val_img_ids,
                )
                latest_metrics = val_metrics

            if val_metrics is not None:
                score_now = float(getattr(val_metrics, metric_key))
                if score_now >= best_metric_val:
                    best_metric_val = score_now
                    save_checkpoint(
                        ckpt_dir / "best.pt",
                        detector=detector,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch,
                        metrics=val_metrics,
                        best_metric_value=best_metric_val,
                        category_mapping=val_dataset.category_mapping,
                        config=config,
                    )

            save_checkpoint(
                ckpt_dir / "last.pt",
                detector=detector,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=val_metrics,
                best_metric_value=best_metric_val,
                category_mapping=val_dataset.category_mapping,
                config=config,
            )

            epoch_record: dict[str, Any] = {
                "epoch": epoch,
                "timestamp_utc": utc_timestamp_iso(),
                "train": train_stats,
                "val_metrics": val_metrics.model_dump(mode="json") if val_metrics else None,
            }
            _append_jsonl(log_path, epoch_record)
            epoch_history.append(epoch_record)

    summary_payload: dict[str, Any] = {
        "milestone": "01_detection_baseline",
        "experiment_name": config.experiment_name,
        "status": "completed",
        "is_research_finding": False,
        "scope_note": (
            "Reproducible object detection baseline infrastructure run; "
            "not a domain-adaptation or meta-learning research finding."
        ),
        "library_version": __version__,
        "created_at_utc": utc_timestamp_iso(),
        "seed": config.seed,
        "device": str(detector.device),
        "model_name": detector.model_name,
        "num_classes": detector.num_classes,
        "num_train_images": len(train_dataset),
        "num_val_images": len(val_dataset),
        "degradation_enabled": config.degradation.enabled,
        "final_val_metrics": latest_metrics.model_dump(mode="json") if latest_metrics else None,
        "best_checkpoint": str(ckpt_dir / "best.pt") if (ckpt_dir / "best.pt").exists() else None,
        "last_checkpoint": str(ckpt_dir / "last.pt") if (ckpt_dir / "last.pt").exists() else None,
        "history": epoch_history,
    }
    atomic_write_text(
        out_dir / "baseline_summary.json",
        json.dumps(summary_payload, indent=2) + "\n",
        overwrite=True,
    )
    return summary_payload
