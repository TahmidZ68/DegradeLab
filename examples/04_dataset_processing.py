"""Example 04: Non-destructive dataset processing preserving class labels and manifest."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from degradelab import DegradationPipeline
from degradelab.datasets import DatasetManifest, process_dataset
from degradelab.utils.io import save_image


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        clean_dir = root / "clean"
        out_dir = root / "degraded"

        for cls_name, val in (("bright", 210), ("dark", 45)):
            for idx in range(2):
                img = np.full((48, 48, 3), val, dtype=np.uint8)
                save_image(img, clean_dir / cls_name / f"sample_{idx}.png")

        pipeline = DegradationPipeline(profile="low_resolution_cctv", seed=42)
        manifest = process_dataset(
            input_dir=clean_dir,
            output_dir=out_dir,
            pipeline=pipeline,
            save_sidecar_metadata=True,
        )
        reloaded = DatasetManifest.load(out_dir / "manifest.json")
        assert reloaded.summary.processed == manifest.summary.processed
        print("Processed:", reloaded.summary.processed)
        print("Manifest entries:", [e.relative_path for e in reloaded.entries])


if __name__ == "__main__":
    main()
