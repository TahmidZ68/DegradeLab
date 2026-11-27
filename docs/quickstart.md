# Five-Minute Quickstart

This guide walks through a complete end-to-end **DegradeLab** workflow using only verified public APIs:

1. Install DegradeLab.
2. Load a sample image (or generate a reproducible synthetic image if no file is present).
3. Apply Gaussian noise and Gaussian blur.
4. Generate severity levels `1..5`.
5. Compose and run a multi-step degradation pipeline.
6. Save degraded images and inspect provenance metadata.
7. Generate visual comparison grids (requires `[viz]`).

---

## Step 1: Install DegradeLab

PyPI publication is not yet available, so install directly from GitHub. For plotting comparison grids in Step 7, include the `viz` extra:

```bash
python -m pip install "degradelab[viz] @ git+https://github.com/TahmidZ68/DegradeLab.git"
```

If you only need image degradation, dataset processing, and CLI usage without Matplotlib plots:

```bash
python -m pip install git+https://github.com/TahmidZ68/DegradeLab.git
```

Verify installation:

```bash
degradelab info
```

---

## Step 2: Run the Complete Quickstart Script

Save the script below as `quickstart_demo.py` anywhere on your machine and run `python quickstart_demo.py`.
If `docs/demo-assets/01_original.png` is present in your working directory, it loads that image; otherwise it deterministically generates a `128 x 128` RGB sample image with NumPy so no external dataset download is needed.

```python
from pathlib import Path
import json
import numpy as np

from degradelab import (
    CorruptionStepConfig,
    DegradationPipeline,
    registry,
)
from degradelab.utils.io import load_image, save_image
from degradelab.utils.metadata import load_metadata, save_metadata


def make_sample_image(size: int = 128) -> np.ndarray:
    """Create a deterministic synthetic RGB sample image when no file is supplied."""
    yy, xx = np.meshgrid(
        np.linspace(0, 255, size, dtype=np.float32),
        np.linspace(0, 255, size, dtype=np.float32),
        indexing="ij",
    )
    img = np.stack([xx, yy, 0.5 * (xx + yy)], axis=2).astype(np.uint8)
    img[24:64, 24:64] = [230, 50, 70]
    img[72:108, 68:112] = [30, 190, 140]
    return img


def main() -> None:
    out_dir = Path("quickstart_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load an existing sample image if available, or generate a synthetic one
    sample_path = Path("docs/demo-assets/01_original.png")
    if sample_path.exists():
        image = load_image(sample_path, mode="rgb")
    else:
        image = make_sample_image(size=128)
        save_image(image, out_dir / "00_synthetic_input.png", overwrite=True)

    # 2. Apply Gaussian noise (severity 3, deterministic seed=42)
    gauss_noise = registry.get("gaussian_noise")
    noise_res = gauss_noise.apply_with_metadata(
        image,
        severity=3,
        seed=42,
        image_id="sample_scene.png",
    )
    save_image(noise_res.image, out_dir / "01_gaussian_noise_s3.png", overwrite=True)

    # 3. Apply Gaussian blur (severity 3)
    gauss_blur = registry.get("gaussian_blur")
    blur_res = gauss_blur.apply_with_metadata(
        image,
        severity=3,
        seed=42,
        image_id="sample_scene.png",
    )
    save_image(blur_res.image, out_dir / "02_gaussian_blur_s3.png", overwrite=True)

    # 4. Generate severity levels 1..5 for Gaussian noise
    severity_dir = out_dir / "severity_sweep"
    for level in range(1, 6):
        degraded = gauss_noise.apply(image, severity=level, seed=42)
        save_image(degraded, severity_dir / f"gaussian_noise_s{level}.png", overwrite=True)

    # 5. Compose a reproducible multi-step degradation pipeline
    pipeline = DegradationPipeline(
        steps=[
            ("low_light", 2),
            CorruptionStepConfig(
                corruption="motion_blur",
                severity=2,
                params={"angle": 25.0},
            ),
            ("gaussian_noise", 2),
            ("jpeg_compression", 3),
        ],
        seed=42,
        name="quickstart_pipeline",
    )
    pipe_res = pipeline.apply_with_metadata(image, image_id="sample_scene.png")

    # 6. Save pipeline output image and provenance metadata
    save_image(pipe_res.image, out_dir / "03_pipeline_output.png", overwrite=True)
    meta_file = save_metadata(
        pipe_res.metadata,
        out_dir / "03_pipeline_output.meta.json",
        format="json",
        overwrite=True,
    )

    # 7. Reload and inspect provenance metadata
    loaded_meta = load_metadata(meta_file)
    print("Pipeline:", loaded_meta.pipeline_name)
    print("Base seed:", loaded_meta.base_seed, "| Image seed:", loaded_meta.image_seed)
    print("Steps executed:", len(loaded_meta.transformations))
    for rec in loaded_meta.transformations:
        print(
            f"  Step {rec.step_index}: {rec.corruption} "
            f"(severity={rec.severity}, schedule={rec.schedule_type}) -> {json.dumps(rec.params)}"
        )

    # 8. Generate visual comparison grids (requires degradelab[viz])
    try:
        from degradelab.visualization import plot_corruption_grid, plot_severity_grid

        plot_severity_grid(
            image,
            "gaussian_noise",
            severities=(1, 2, 3, 4, 5),
            seed=42,
            output_path=out_dir / "04_severity_grid.png",
            dpi=120,
            overwrite=True,
        )
        plot_corruption_grid(
            image,
            ["gaussian_noise", "gaussian_blur", "motion_blur", "low_light", "fog", "jpeg_compression"],
            severity=3,
            seed=42,
            ncols=4,
            output_path=out_dir / "05_corruption_grid.png",
            dpi=120,
            overwrite=True,
        )
        print("Saved visualization grids to:", out_dir.resolve())
    except Exception as exc:
        print("Skipped optional Matplotlib grids (install '[viz]' to enable):", exc)


if __name__ == "__main__":
    main()
```

---

## Step 3: Expected Output

Running the script creates `quickstart_outputs/` containing:
- Single-step outputs (`01_gaussian_noise_s3.png`, `02_gaussian_blur_s3.png`)
- Five severity outputs (`severity_sweep/gaussian_noise_s1.png` through `s5.png`)
- Multi-step pipeline image and provenance JSON (`03_pipeline_output.png`, `03_pipeline_output.meta.json`)
- Comparison figures (`04_severity_grid.png`, `05_corruption_grid.png`) when Matplotlib (`[viz]`) is installed

And prints an audited trace of every step:

```text
Pipeline: quickstart_pipeline
Base seed: 42 | Image seed: 7404616088086597800
Steps executed: 4
  Step 0: low_light (severity=2, schedule=degradelab) -> {"exposure_factor": 0.55, "gamma": 1.25}
  Step 1: motion_blur (severity=2, schedule=degradelab) -> {"kernel_size": 9, "angle": 25.0}
  Step 2: gaussian_noise (severity=2, schedule=degradelab) -> {"std": 0.05, "mean": 0.0}
  Step 3: jpeg_compression (severity=3, schedule=degradelab) -> {"quality": 35}
Saved visualization grids to: .../quickstart_outputs
```

---

## Step 4: Try the Same Workflow from the CLI

```bash
# Single corruption with provenance sidecar (.meta.json)
degradelab apply -i docs/demo-assets/01_original.png -o out_noise.png -c gaussian_noise -s 3 --seed 42 --save-metadata

# Built-in YAML scenario profile on a single image or whole folder
degradelab profile inspect nighttime_surveillance
degradelab profile apply -n nighttime_surveillance -i docs/demo-assets/01_original.png -o out_night.png --seed 42
```

For full CLI reference, visualization charts, dataset processing, and evaluation protocols, see:
- [README.md](../README.md)
- [docs/corruptions.md](corruptions.md)
- [docs/reproducibility.md](reproducibility.md)
- [docs/visualization.md](visualization.md)
- [docs/benchmark_compatibility.md](benchmark_compatibility.md)
