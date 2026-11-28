"""CLI for Phase 2A COCO-pretrained zero-shot evaluation on ExDark."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal, cast

from degradelab.detection.exdark import (
    AnnotationGeometryRun,
    ClassScopeRun,
    ExDarkZeroShotEvalConfig,
    SplitSource,
    evaluate_exdark_zeroshot,
    load_zeroshot_config,
)


def _default_annotations_path(split_source: SplitSource, split_name: str) -> Path:
    base = Path("experiments/runs/exdark_audit")
    subdir = "duplicate_aware_splits" if split_source == "duplicate_aware" else "coco_splits"
    return base / subdir / f"{split_name}.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 2A Zero-Shot Evaluator: evaluate Torchvision COCO-pretrained Faster R-CNN "
            "(91-slot head preserved) on frozen ExDark official or duplicate-aware splits."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML/JSON ExDarkZeroShotEvalConfig path.",
    )
    parser.add_argument(
        "--split-source",
        choices=("official", "duplicate_aware", "custom"),
        default=None,
        help="Split regime ('official' or 'duplicate_aware').",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default=None,
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Path to ExDark image root (default: data/ExDark/ExDark).",
    )
    parser.add_argument(
        "--annotations-json",
        type=Path,
        default=None,
        help="Explicit COCO split JSON override.",
    )
    parser.add_argument(
        "--exdark-root",
        type=Path,
        default=None,
        help="Path to raw ExDark root (required for raw annotation sensitivity).",
    )
    parser.add_argument(
        "--class-scope",
        choices=("all_12", "strict_10", "both"),
        default=None,
        help="Evaluate 12 ExDark classes, strict 10 unambiguous classes, or both.",
    )
    parser.add_argument(
        "--annotation-geometry",
        choices=("clipped", "raw", "both"),
        default=None,
        help="Evaluate clipped annotations, raw bbGt sensitivity, or both.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Limit evaluation to a deterministic stratified subset (CPU smoke testing).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Execution device ('auto', 'cpu', 'cuda').",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Separate experiment output directory (never modifies frozen splits).",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Use randomly initialized 91-class head (offline CI smoke only).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=True,
        help="Overwrite existing output files in output_dir.",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run Track 2A zero-shot ExDark evaluation and return compact run summary."""
    args = build_parser().parse_args(argv)
    config = (
        load_zeroshot_config(args.config)
        if args.config is not None
        else ExDarkZeroShotEvalConfig()
    )

    updates: dict[str, Any] = {}
    split_source: SplitSource = config.split_source
    split_name: Literal["train", "val", "test"] = config.split_name
    if args.split_source is not None:
        split_source = cast(SplitSource, args.split_source)
        updates["split_source"] = split_source
    if args.split is not None:
        split_name = cast(Literal["train", "val", "test"], args.split)
        updates["split_name"] = split_name
    if args.annotations_json is not None:
        updates["annotations_json"] = args.annotations_json
    elif args.split_source is not None or args.split is not None:
        updates["annotations_json"] = _default_annotations_path(split_source, split_name)

    if args.images_dir is not None:
        updates["images_dir"] = args.images_dir
    if args.exdark_root is not None:
        updates["exdark_root"] = args.exdark_root
    if args.class_scope is not None:
        updates["class_scope"] = cast(ClassScopeRun, args.class_scope)
    if args.annotation_geometry is not None:
        updates["annotation_geometry"] = cast(AnnotationGeometryRun, args.annotation_geometry)
    if args.max_images is not None:
        updates["max_images"] = args.max_images
    if args.batch_size is not None:
        updates["batch_size"] = args.batch_size
    if args.device is not None:
        updates["device"] = args.device
    if args.output_dir is not None:
        updates["output_dir"] = args.output_dir
    if args.no_pretrained:
        updates["model"] = config.model.model_copy(
            update={"pretrained": False, "pretrained_backbone": False}
        )
    if updates:
        config = config.model_copy(update=updates)

    report = evaluate_exdark_zeroshot(config)
    summary = {
        "evaluation_scope": report.evaluation_scope,
        "evaluated_images": report.evaluated_images,
        "source_split_total_images": report.source_split_total_images,
        "coco_head_preserved": report.model_provenance.coco_head_preserved,
        "classifier_out_features": report.model_provenance.classifier_out_features,
        "protocols": [
            {
                "protocol_id": r.protocol_id,
                "ap": round(r.overall.metrics.ap, 4),
                "ap50": round(r.overall.metrics.ap50, 4),
                "gt_boxes": r.overall.num_ground_truth,
                "preds": r.overall.num_predictions,
            }
            for r in report.runs
        ],
        "output_dir": str(config.output_dir),
    }
    print(f"Phase 2A Zero-Shot evaluation complete: {summary}")
    return summary


if __name__ == "__main__":
    main()
