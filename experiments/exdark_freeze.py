"""Generate an immutable Phase 1 ExDark benchmark freeze manifest with SHA-256 checksums."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

from degradelab.detection.exdark import BBOX_ANOMALY_POLICY
from degradelab.utils.metadata import atomic_write_text, utc_timestamp_iso

FREEZE_VERSION = "1.0.0"

_FREEZE_ARTIFACT_REL_PATHS: tuple[str, ...] = (
    "coco_splits/train.json",
    "coco_splits/val.json",
    "coco_splits/test.json",
    "coco_splits/split_manifest.json",
    "duplicate_aware_splits/train.json",
    "duplicate_aware_splits/val.json",
    "duplicate_aware_splits/test.json",
    "duplicate_aware_split_manifest.json",
    "category_mapping_report.json",
    "category_mapping_report.md",
    "exdark_audit_report.json",
    "exdark_audit_report.md",
    "exdark_anomaly_report.json",
    "exdark_anomaly_report.md",
    "exact_duplicate_report.json",
    "exact_duplicate_report.md",
    "near_duplicate_report.json",
    "near_duplicate_report.md",
    "coco_pretraining_overlap_report.json",
    "coco_pretraining_overlap_report.md",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _collect_environment_snapshot() -> dict[str, Any]:
    cuda_available = False
    cuda_version: str | None = None
    device_count = 0
    gpu_names: list[str] = []
    torch_version = _pkg_version("torch")
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        cuda_version = str(torch.version.cuda) if torch.version.cuda is not None else None
        device_count = int(torch.cuda.device_count()) if cuda_available else 0
        gpu_names = [str(torch.cuda.get_device_name(i)) for i in range(device_count)]
    except Exception:
        pass

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_logical_cores": os.cpu_count(),
        "torch_version": torch_version,
        "torchvision_version": _pkg_version("torchvision"),
        "pycocotools_version": _pkg_version("pycocotools"),
        "opencv_version": _pkg_version("opencv-python-headless") or _pkg_version("opencv-python"),
        "numpy_version": _pkg_version("numpy"),
        "pydantic_version": _pkg_version("pydantic"),
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "cuda_device_count": device_count,
        "gpu_names": gpu_names,
    }


def _load_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _build_markdown(manifest: dict[str, Any]) -> str:
    env = manifest["environment"]
    splits = manifest["splits"]
    integrity = manifest["integrity_summary"]
    lines: list[str] = [
        "# ExDark Phase 1 Benchmark Freeze Manifest",
        "",
        f"- **Freeze Version:** `{manifest['freeze_version']}`",
        f"- **Generated UTC:** `{manifest['generated_at_utc']}`",
        f"- **ExDark Root:** `{manifest['exdark_root']}`",
        f"- **Audit Directory:** `{manifest['audit_dir']}`",
        f"- **imageclasslist.txt SHA-256:** `{manifest['imageclasslist_sha256']}`",
        "",
        "## Compute & Environment Profile",
        "",
        f"- **OS / Python:** `{env['platform']}` | Python `{env['python_version']}`",
        f"- **CPU Logical Cores:** `{env['cpu_logical_cores']}`",
        f"- **PyTorch / Torchvision:** `{env['torch_version']}` / `{env['torchvision_version']}`",
        f"- **CUDA Available:** `{env['cuda_available']}` (devices={env['cuda_device_count']})",
        (
            "- **Training Compute Implication:** Local environment is CPU-only; full "
            "multi-epoch Faster R-CNN fine-tuning (Phase 2B) should run on CUDA GPU hardware "
            "using identical frozen configs and split JSONs, while zero-shot subset validation "
            "and smoke tests can run locally."
            if not env["cuda_available"]
            else f"- **GPUs Detected:** {', '.join(env['gpu_names'])}"
        ),
        "",
        "## Frozen Dataset Splits & Counts",
        "",
        "| Protocol | Label | Train | Val | Test | Total | Group Overlap |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| **Official (Loh & Chan)** | `official` | {splits['official']['counts']['train']} | "
        f"{splits['official']['counts']['val']} | {splits['official']['counts']['test']} | "
        f"{splits['official']['total']} | exact_cross={integrity['exact_cross_split_groups']}, "
        f"near_cross={integrity['near_cross_split_pairs']} |",
        f"| **Custom Research** | `{splits['duplicate_aware']['label']}` | "
        f"{splits['duplicate_aware']['counts']['train']} | "
        f"{splits['duplicate_aware']['counts']['val']} | "
        f"{splits['duplicate_aware']['counts']['test']} | "
        f"{splits['duplicate_aware']['total']} | "
        f"{splits['duplicate_aware']['group_overlap_count']} |",
        "",
        "## Frozen Integrity & Policy Summary",
        "",
        f"- **Images / Metadata Matched / Valid Boxes:** {integrity['total_images']} / "
        f"{integrity['metadata_matched_images']} / {integrity['total_valid_boxes']}",
        f"- **Out-of-Bounds Boxes:** {integrity['out_of_bounds_boxes']} (clipped in export/loader)",
        f"- **Empty-Box Images:** {integrity['zero_box_images']} "
        f"(`Motorbike/2015_05894.jpg` in official `train`; retained in JSON exports, dropped "
        "during training only when `filter_empty_targets=True`)",
        f"- **Exact SHA-256 Duplicate Pairs:** {integrity['exact_duplicate_groups']} "
        f"({integrity['exact_cross_split_groups']} cross official splits)",
        f"- **Confirmed Near-Duplicate Pairs:** {integrity['near_duplicate_confirmed']} "
        f"({integrity['near_cross_split_pairs']} cross official splits)",
        f"- **COCO Pretraining Overlap:** `{integrity['coco_audit_status']}` "
        "(cannot claim zero overlap without local COCO corpus)",
        f"- **Policy:** `{manifest['bbox_anomaly_policy']}`",
        "",
        "## Frozen Artifact Checksums (SHA-256)",
        "",
        "| Artifact | Size (bytes) | SHA-256 |",
        "|---|---:|---|",
    ]
    for item in manifest["artifacts"]:
        lines.append(f"| `{item['relative_path']}` | {item['size_bytes']} | `{item['sha256']}` |")
    lines.append("")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Lock Phase 1 ExDark splits, audit reports, and environment checksums."
    )
    parser.add_argument("--exdark-root", type=Path, default=Path("data/ExDark"))
    parser.add_argument("--audit-dir", type=Path, default=Path("experiments/runs/exdark_audit"))
    parser.add_argument("--overwrite", action="store_true", default=True)
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    exdark_root: Path = args.exdark_root
    audit_dir: Path = args.audit_dir

    imageclasslist = exdark_root / "ExDark_Annno" / "imageclasslist.txt"
    if not imageclasslist.exists():
        imageclasslist = exdark_root / "Groundtruth" / "imageclasslist.txt"

    official_manifest = _load_json(audit_dir / "coco_splits" / "split_manifest.json")
    dup_manifest = _load_json(audit_dir / "duplicate_aware_split_manifest.json")
    audit_report = _load_json(audit_dir / "exdark_audit_report.json")
    anomaly_report = _load_json(audit_dir / "exdark_anomaly_report.json")
    exact_report = _load_json(audit_dir / "exact_duplicate_report.json")
    near_report = _load_json(audit_dir / "near_duplicate_report.json")
    coco_report = _load_json(audit_dir / "coco_pretraining_overlap_report.json")

    artifacts: list[dict[str, Any]] = []
    for rel in _FREEZE_ARTIFACT_REL_PATHS:
        target = audit_dir / rel
        if not target.exists():
            raise FileNotFoundError(f"Missing Phase 1 freeze artifact: {target}")
        artifacts.append(
            {
                "relative_path": rel,
                "size_bytes": target.stat().st_size,
                "sha256": _sha256_file(target),
            }
        )

    freeze_manifest: dict[str, Any] = {
        "freeze_version": FREEZE_VERSION,
        "generated_at_utc": utc_timestamp_iso(),
        "exdark_root": str(exdark_root),
        "audit_dir": str(audit_dir),
        "imageclasslist_path": str(imageclasslist),
        "imageclasslist_sha256": _sha256_file(imageclasslist),
        "environment": _collect_environment_snapshot(),
        "bbox_anomaly_policy": BBOX_ANOMALY_POLICY,
        "splits": {
            "official": {
                "strategy": "official",
                "counts": official_manifest["split_summary"]["split_counts"],
                "total": sum(official_manifest["split_summary"]["split_counts"].values()),
            },
            "duplicate_aware": {
                "label": dup_manifest["split_label"],
                "seed": dup_manifest["seed"],
                "algorithm": dup_manifest["algorithm"],
                "counts": dup_manifest["split_counts"],
                "total": dup_manifest["total_images"],
                "group_overlap_count": dup_manifest["group_overlap_count"],
            },
        },
        "integrity_summary": {
            "total_images": audit_report["total_images"],
            "metadata_matched_images": audit_report["imageclasslist_matched_count"],
            "total_valid_boxes": audit_report["total_annotations"],
            "out_of_bounds_boxes": anomaly_report["out_of_bounds_count"],
            "zero_box_images": anomaly_report["zero_box_images_count"],
            "exact_duplicate_groups": exact_report["duplicate_group_count"],
            "exact_cross_split_groups": exact_report["cross_split_group_count"],
            "near_duplicate_confirmed": near_report["confirmed_pair_count"],
            "near_cross_split_pairs": near_report["confirmed_cross_split_count"],
            "coco_audit_status": coco_report["audit_status"],
        },
        "artifacts": artifacts,
    }

    json_out = audit_dir / "benchmark_freeze_manifest.json"
    md_out = audit_dir / "benchmark_freeze_manifest.md"
    atomic_write_text(
        json_out, json.dumps(freeze_manifest, indent=2) + "\n", overwrite=args.overwrite
    )
    atomic_write_text(md_out, _build_markdown(freeze_manifest), overwrite=args.overwrite)
    print(f"Benchmark freeze v{FREEZE_VERSION} saved ({len(artifacts)} artifacts hashed).")
    return freeze_manifest


if __name__ == "__main__":
    main()
