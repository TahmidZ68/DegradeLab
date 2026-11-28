"""CLI script to audit ExDark, generate COCO mapping reports, and export reproducible splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from degradelab.detection.exdark import (
    ExDarkBenchmarkConfig,
    audit_and_anomaly_exdark_dataset,
    create_synthetic_exdark_dataset,
    export_exdark_coco_splits,
    generate_exdark_coco_mapping_report,
    load_exdark_config,
)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for the ExDark dataset audit CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Audit an ExDark dataset directory, generate ExDark-to-COCO mapping reports, "
            "and export reproducible non-destructive COCO split JSONs."
        )
    )
    parser.add_argument("--config", type=Path, default=None, help="Benchmark config YAML/JSON.")
    parser.add_argument("--exdark-root", type=Path, default=None, help="ExDark dataset root dir.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Report output directory.")
    parser.add_argument(
        "--split-strategy",
        choices=["official", "stratified"],
        default=None,
        help="Split strategy override.",
    )
    parser.add_argument(
        "--label-space",
        choices=["exdark", "coco"],
        default=None,
        help="Target label space for exported COCO split JSONs.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for stratified split.")
    parser.add_argument(
        "--exclude-ambiguous",
        action="store_true",
        help="Exclude semantically ambiguous classes (Cup, Table) from COCO mapping/export.",
    )
    parser.add_argument(
        "--no-export-splits",
        action="store_true",
        help="Skip exporting train/val/test COCO JSON split files.",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Generate a synthetic ExDark-layout fixture under output_dir and audit it.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run ExDark dataset audit, mapping report, and optional split export."""
    args = build_parser().parse_args(argv)

    if args.config is not None:
        cfg = load_exdark_config(args.config)
    elif args.synthetic_smoke:
        out_dir = args.output_dir or Path("experiments/runs/exdark_synthetic_audit")
        synth_root = create_synthetic_exdark_dataset(
            out_dir / "synthetic_exdark",
            images_per_class=4,
            seed=args.seed if args.seed is not None else 42,
            include_edge_cases=True,
            overwrite=True,
        )
        cfg = ExDarkBenchmarkConfig(
            benchmark_name="exdark_synthetic_smoke",
            exdark_root=synth_root,
            output_dir=out_dir,
            overwrite=True,
        )
    elif args.exdark_root is not None:
        cfg = ExDarkBenchmarkConfig(
            exdark_root=args.exdark_root,
            output_dir=args.output_dir or Path("experiments/runs/exdark_audit"),
        )
    else:
        raise SystemExit("Provide --config <yaml>, --exdark-root <dir>, or --synthetic-smoke.")

    if args.exdark_root is not None:
        cfg.exdark_root = args.exdark_root
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.split_strategy is not None:
        cfg.split_strategy = args.split_strategy
    if args.label_space is not None:
        cfg.label_space = args.label_space
    if args.seed is not None:
        cfg.split_seed = args.seed
    if args.exclude_ambiguous:
        cfg.exclude_ambiguous_classes = True
    if args.no_export_splits:
        cfg.export_coco_splits = False
    if args.overwrite:
        cfg.overwrite = True

    out_dir = cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mapping_report = generate_exdark_coco_mapping_report(
        exclude_ambiguous=cfg.exclude_ambiguous_classes
    )
    mapping_json = mapping_report.save_json(
        out_dir / "category_mapping_report.json",
        overwrite=cfg.overwrite,
    )
    mapping_md = mapping_report.save_markdown(
        out_dir / "category_mapping_report.md",
        overwrite=cfg.overwrite,
    )

    audit_report, anomaly_report, records = audit_and_anomaly_exdark_dataset(
        cfg.exdark_root,
        images_dir=cfg.images_dir,
        annotations_dir=cfg.annotations_dir,
        imageclasslist_path=cfg.imageclasslist_path,
        split_strategy=cfg.split_strategy,
        split_ratios=cfg.split_ratios,
        split_seed=cfg.split_seed,
    )
    audit_json = audit_report.save_json(
        out_dir / "exdark_audit_report.json",
        overwrite=cfg.overwrite,
    )
    audit_md = audit_report.save_markdown(
        out_dir / "exdark_audit_report.md",
        overwrite=cfg.overwrite,
    )
    anomaly_json = anomaly_report.save_json(
        out_dir / "exdark_anomaly_report.json",
        overwrite=cfg.overwrite,
    )
    anomaly_md = anomaly_report.save_markdown(
        out_dir / "exdark_anomaly_report.md",
        overwrite=cfg.overwrite,
    )

    exported_splits: dict[str, str] = {}
    if cfg.export_coco_splits:
        files, _ = export_exdark_coco_splits(
            records,
            out_dir / "coco_splits",
            strategy=cfg.split_strategy,
            ratios=cfg.split_ratios,
            seed=cfg.split_seed,
            label_space=cfg.label_space,
            exclude_ambiguous=cfg.exclude_ambiguous_classes,
            include_ignore=cfg.include_ignore_boxes,
            overwrite=cfg.overwrite,
        )
        exported_splits = {k: str(v) for k, v in files.items()}

    payload = {
        "status": "completed",
        "total_images": audit_report.total_images,
        "total_annotations": audit_report.total_annotations,
        "total_issues": audit_report.total_issues,
        "out_of_bounds_boxes": anomaly_report.out_of_bounds_count,
        "zero_box_images": anomaly_report.zero_box_images_count,
        "content_duplicate_groups": anomaly_report.content_duplicate_groups_count,
        "cross_split_content_duplicates": anomaly_report.cross_split_content_duplicates_count,
        "split_counts": audit_report.split_statistics.split_counts,
        "official_protocol_matches": audit_report.split_statistics.official_protocol_matches,
        "artifacts": {
            "audit_json": str(audit_json),
            "audit_markdown": str(audit_md),
            "anomaly_json": str(anomaly_json),
            "anomaly_markdown": str(anomaly_md),
            "mapping_json": str(mapping_json),
            "mapping_markdown": str(mapping_md),
            "coco_splits": exported_splits,
        },
    }
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    main()
