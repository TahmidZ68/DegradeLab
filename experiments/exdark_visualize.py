"""CLI script to generate ExDark bounding-box, illumination, and distribution figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from degradelab.detection.exdark import (
    ExDarkBenchmarkConfig,
    audit_exdark_dataset,
    create_synthetic_exdark_dataset,
    load_exdark_config,
    plot_exdark_bbox_distributions,
    plot_exdark_class_distribution,
    plot_exdark_lighting_gallery,
    plot_exdark_samples_with_boxes,
)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for the ExDark visualization CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Visualize ExDark images with bounding boxes, illumination condition samples, "
            "class distributions, and bounding-box size distributions."
        )
    )
    parser.add_argument("--config", type=Path, default=None, help="Benchmark config YAML/JSON.")
    parser.add_argument("--exdark-root", type=Path, default=None, help="ExDark dataset root dir.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Figure output directory.")
    parser.add_argument("--max-samples", type=int, default=None, help="Sample count for bbox grid.")
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Generate a synthetic ExDark-layout fixture and render verification figures.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing figures.")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Generate and save all ExDark visualization figures."""
    args = build_parser().parse_args(argv)

    if args.config is not None:
        cfg = load_exdark_config(args.config)
    elif args.synthetic_smoke:
        out_dir = args.output_dir or Path("experiments/runs/exdark_synthetic_viz")
        synth_root = create_synthetic_exdark_dataset(
            out_dir / "synthetic_exdark",
            images_per_class=4,
            seed=42,
            overwrite=True,
        )
        cfg = ExDarkBenchmarkConfig(
            benchmark_name="exdark_synthetic_viz",
            exdark_root=synth_root,
            output_dir=out_dir,
            overwrite=True,
        )
    elif args.exdark_root is not None:
        cfg = ExDarkBenchmarkConfig(
            exdark_root=args.exdark_root,
            output_dir=args.output_dir or Path("experiments/runs/exdark_viz"),
        )
    else:
        raise SystemExit("Provide --config <yaml>, --exdark-root <dir>, or --synthetic-smoke.")

    if args.exdark_root is not None:
        cfg.exdark_root = args.exdark_root
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.max_samples is not None:
        cfg.max_visualization_samples = args.max_samples
    if args.overwrite:
        cfg.overwrite = True

    fig_dir = cfg.output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    audit_report, records = audit_exdark_dataset(
        cfg.exdark_root,
        images_dir=cfg.images_dir,
        annotations_dir=cfg.annotations_dir,
        imageclasslist_path=cfg.imageclasslist_path,
        split_strategy=cfg.split_strategy,
        split_ratios=cfg.split_ratios,
        split_seed=cfg.split_seed,
    )

    samples_path = fig_dir / "exdark_samples_with_boxes.png"
    lighting_path = fig_dir / "exdark_lighting_gallery.png"
    classes_path = fig_dir / "exdark_class_distribution.png"
    bboxes_path = fig_dir / "exdark_bbox_distributions.png"

    plot_exdark_samples_with_boxes(
        records,
        max_samples=cfg.max_visualization_samples,
        output_path=samples_path,
        overwrite=cfg.overwrite,
    )
    plot_exdark_lighting_gallery(
        records,
        output_path=lighting_path,
        overwrite=cfg.overwrite,
    )
    plot_exdark_class_distribution(
        audit_report,
        output_path=classes_path,
        overwrite=cfg.overwrite,
    )
    plot_exdark_bbox_distributions(
        records,
        output_path=bboxes_path,
        overwrite=cfg.overwrite,
    )

    payload = {
        "status": "completed",
        "figures": {
            "samples_with_boxes": str(samples_path),
            "lighting_gallery": str(lighting_path),
            "class_distribution": str(classes_path),
            "bbox_distributions": str(bboxes_path),
        },
    }
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    main()
