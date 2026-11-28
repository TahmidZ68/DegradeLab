"""Runnable Milestone 01 object detection baseline experiment CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from degradelab.detection import (
    DatasetConfig,
    DetectionExperimentConfig,
    ModelConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
    TransformConfig,
    create_synthetic_coco_dataset,
    load_detection_config,
    run_detection_baseline,
)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the detection baseline runner."""
    parser = argparse.ArgumentParser(
        description=(
            "Milestone 01: Reproducible Faster R-CNN object detection baseline "
            "(supports COCO datasets, synthetic CPU smoke fixtures, and DegradeLab "
            "photometric degradation)."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a YAML or JSON DetectionExperimentConfig file.",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Generate a small synthetic COCO dataset under output_dir and run a CPU smoke test.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override experiment output directory.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override execution device ('auto', 'cpu', 'cuda').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and run COCO validation evaluation only.",
    )
    parser.add_argument(
        "--eval-annotations",
        type=Path,
        default=None,
        help="Optional COCO annotation JSON override for --eval-only (e.g., held-out test.json).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint path to resume training or run --eval-only.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable COCO pretrained Faster R-CNN weights (for offline smoke testing).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing logs in output_dir.",
    )
    return parser


def _build_synthetic_smoke_config(
    output_dir: Path,
    *,
    seed: int,
    pretrained: bool,
) -> DetectionExperimentConfig:
    fixture_paths = create_synthetic_coco_dataset(
        output_dir / "synthetic_coco",
        num_train_images=4,
        num_val_images=2,
        image_size=(160, 160),
        seed=seed,
        overwrite=True,
    )
    return DetectionExperimentConfig(
        experiment_name="milestone01_synthetic_smoke",
        output_dir=output_dir,
        seed=seed,
        deterministic=True,
        device="cpu",
        overwrite=True,
        dataset=DatasetConfig(
            train_images_dir=fixture_paths["train_images_dir"],
            train_annotations=fixture_paths["train_annotations"],
            val_images_dir=fixture_paths["val_images_dir"],
            val_annotations=fixture_paths["val_annotations"],
        ),
        transforms=TransformConfig(
            horizontal_flip_prob=0.5,
            allow_geometric_degradations=False,
        ),
        model=ModelConfig(
            architecture="fasterrcnn_resnet50_fpn_v2",
            pretrained=pretrained,
            pretrained_backbone=pretrained,
            min_size=160,
            max_size=256,
            box_score_thresh=0.05,
        ),
        optimizer=OptimizerConfig(name="sgd", lr=0.005, momentum=0.9, weight_decay=0.0005),
        scheduler=SchedulerConfig(name="step_lr", step_size=1, gamma=0.5),
        training=TrainingConfig(
            epochs=1,
            batch_size=2,
            eval_batch_size=2,
            num_workers=0,
            log_every_n_steps=1,
        ),
    )


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Parse CLI arguments, execute baseline run, and print JSON summary."""
    args = build_parser().parse_args(argv)

    if args.config is not None:
        cfg = load_detection_config(args.config)
    elif args.synthetic_smoke:
        out_dir = args.output_dir or Path("experiments/runs/milestone01_synthetic_smoke")
        cfg = _build_synthetic_smoke_config(
            out_dir,
            seed=args.seed if args.seed is not None else 42,
            pretrained=not args.no_pretrained,
        )
    else:
        raise SystemExit("Provide either --config <path.yaml> or --synthetic-smoke.")

    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.device is not None:
        cfg.device = args.device
    if args.seed is not None:
        cfg.seed = args.seed
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.eval_annotations is not None:
        cfg.dataset.val_annotations = args.eval_annotations
    if args.no_pretrained:
        cfg.model.pretrained = False
        cfg.model.pretrained_backbone = False
    if args.overwrite:
        cfg.overwrite = True

    summary = run_detection_baseline(
        cfg,
        eval_only=args.eval_only,
        checkpoint_path=args.checkpoint,
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
