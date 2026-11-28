"""CLI for ExDark duplicate, near-duplicate, custom group-aware split, and COCO overlap audits.

Preserves original ExDark dataset files and existing official COCO split exports untouched.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from degradelab.detection.exdark import (
    DEFAULT_CUSTOM_SPLIT_RATIOS,
    DEFAULT_DHASH_MAX_DISTANCE,
    DEFAULT_MIN_PIXEL_CORR,
    DEFAULT_PHASH_MAX_DISTANCE,
    analyze_exact_duplicates,
    analyze_near_duplicates,
    audit_coco_pretraining_overlap,
    build_exdark_anomaly_report,
    compute_image_signatures,
    discover_exdark_dataset,
    export_duplicate_aware_splits,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run ExDark exact-duplicate, perceptual near-duplicate, custom duplicate-aware "
            "research split, COCO pretraining overlap, and refreshed anomaly audits without "
            "modifying data/ExDark or existing official coco_splits outputs."
        )
    )
    parser.add_argument(
        "--exdark-root",
        type=Path,
        default=Path("data/ExDark"),
        help="Path to staged ExDark dataset root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/runs/exdark_audit"),
        help="Directory where duplicate audit reports and custom split outputs are written.",
    )
    parser.add_argument(
        "--coco-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional local MS COCO image directory for overlap audit (repeatable).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for custom duplicate-aware split.",
    )
    parser.add_argument(
        "--dhash-threshold",
        type=int,
        default=DEFAULT_DHASH_MAX_DISTANCE,
        help="Maximum 64-bit dHash Hamming distance for near-duplicate screening.",
    )
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=DEFAULT_PHASH_MAX_DISTANCE,
        help="Maximum 64-bit pHash Hamming distance for near-duplicate screening.",
    )
    parser.add_argument(
        "--min-corr",
        type=float,
        default=DEFAULT_MIN_PIXEL_CORR,
        help="Minimum 32x32 grayscale Pearson correlation to confirm a candidate near-duplicate.",
    )
    parser.add_argument(
        "--exact-only-split",
        action="store_true",
        help="Only group exact SHA-256 duplicates in the custom split (exclude near-duplicates).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=True,
        help="Overwrite existing duplicate-audit deliverable files.",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Execute duplicate, near-duplicate, custom split, and COCO overlap audits."""
    args = _build_parser().parse_args(argv)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    discovery = discover_exdark_dataset(args.exdark_root)
    signatures = compute_image_signatures(
        [(rec.relative_path, rec.image_path) for rec in discovery.records]
    )

    exact_report = analyze_exact_duplicates(
        discovery.records,
        dataset_root=args.exdark_root,
        signatures=signatures,
    )
    exact_report.save_json(out_dir / "exact_duplicate_report.json", overwrite=args.overwrite)
    exact_report.save_markdown(out_dir / "exact_duplicate_report.md", overwrite=args.overwrite)

    near_report = analyze_near_duplicates(
        discovery.records,
        dataset_root=args.exdark_root,
        signatures=signatures,
        dhash_threshold=args.dhash_threshold,
        phash_threshold=args.phash_threshold,
        min_pixel_correlation=args.min_corr,
    )
    near_report.save_json(out_dir / "near_duplicate_report.json", overwrite=args.overwrite)
    near_report.save_markdown(out_dir / "near_duplicate_report.md", overwrite=args.overwrite)

    include_near = not args.exact_only_split
    split_manifest, _, _ = export_duplicate_aware_splits(
        args.exdark_root,
        out_dir / "duplicate_aware_splits",
        manifest_path=out_dir / "duplicate_aware_split_manifest.json",
        ratios=DEFAULT_CUSTOM_SPLIT_RATIOS,
        seed=args.seed,
        include_confirmed_near_duplicates=include_near,
        overwrite=args.overwrite,
        discovery_records=discovery.records,
        signatures=signatures,
        exact_report=exact_report,
        near_report=near_report,
    )

    coco_report = audit_coco_pretraining_overlap(
        discovery.records,
        exdark_root=args.exdark_root,
        coco_dirs=args.coco_dir,
        signatures=signatures,
        dhash_threshold=args.dhash_threshold,
        phash_threshold=args.phash_threshold,
        min_pixel_correlation=args.min_corr,
    )
    coco_report.save_json(
        out_dir / "coco_pretraining_overlap_report.json", overwrite=args.overwrite
    )
    coco_report.save_markdown(
        out_dir / "coco_pretraining_overlap_report.md", overwrite=args.overwrite
    )

    # Refresh anomaly report with updated empty-image policy & official split map without
    # modifying existing official coco_splits/* files.
    official_map: dict[str, str | None] = {
        rec.relative_path: rec.official_split_name for rec in discovery.records
    }
    anomaly_report = build_exdark_anomaly_report(
        discovery,
        split_assignment=official_map,
        check_content_duplicates=True,
    )
    anomaly_report.save_json(out_dir / "exdark_anomaly_report.json", overwrite=args.overwrite)
    anomaly_report.save_markdown(out_dir / "exdark_anomaly_report.md", overwrite=args.overwrite)

    summary = {
        "total_images": len(discovery.records),
        "exact_duplicate_groups": exact_report.duplicate_group_count,
        "exact_cross_split_groups": exact_report.cross_split_group_count,
        "near_duplicate_candidates": near_report.candidate_pair_count,
        "near_duplicate_confirmed": near_report.confirmed_pair_count,
        "near_duplicate_false_positives": near_report.false_positive_pair_count,
        "custom_split_counts": dict(split_manifest.split_counts),
        "custom_split_group_overlap": split_manifest.group_overlap_count,
        "coco_audit_status": coco_report.audit_status,
        "zero_box_images_count": anomaly_report.zero_box_images_count,
    }
    print(f"ExDark duplicate & overlap audit complete: {summary}")
    return summary


if __name__ == "__main__":
    main()
