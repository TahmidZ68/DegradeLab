"""Example 08: Generate reproducible visual demonstrations with DegradeLab (requires [viz])."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from degradelab import CorruptionStepConfig, DegradationPipeline, registry
from degradelab.utils.io import save_image
from degradelab.visualization import (
    plot_corruption_grid,
    plot_pipeline_steps,
    plot_severity_grid,
)


def make_demo_scene(size: int = 256) -> np.ndarray:
    """Create a deterministic 256x256 RGB synthetic scene rich in edges, sky, and textures."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    img = np.zeros((size, size, 3), dtype=np.float32)

    # Sky gradient (top 55%)
    sky_mask = yy < 0.55
    img[:, :, 0] = np.where(sky_mask, 0.22 + 0.35 * (yy / 0.55), 0.18)
    img[:, :, 1] = np.where(sky_mask, 0.48 + 0.28 * (yy / 0.55), 0.20)
    img[:, :, 2] = np.where(sky_mask, 0.88 - 0.15 * (yy / 0.55), 0.22)

    # Warm sun glow
    sun_dist = np.sqrt((xx - 0.78) ** 2 + (yy - 0.18) ** 2)
    sun = np.exp(-((sun_dist / 0.10) ** 2))
    img[:, :, 0] = np.clip(img[:, :, 0] + 0.55 * sun, 0.0, 1.0)
    img[:, :, 1] = np.clip(img[:, :, 1] + 0.45 * sun, 0.0, 1.0)
    img[:, :, 2] = np.clip(img[:, :, 2] + 0.20 * sun, 0.0, 1.0)

    # Asphalt road & perspective lane stripes (bottom 45%)
    road_t = np.clip((yy - 0.55) / 0.45, 0.0, 1.0)
    road_mask = yy >= 0.55
    img[:, :, 0] = np.where(road_mask, 0.22 - 0.06 * road_t, img[:, :, 0])
    img[:, :, 1] = np.where(road_mask, 0.23 - 0.06 * road_t, img[:, :, 1])
    img[:, :, 2] = np.where(road_mask, 0.26 - 0.06 * road_t, img[:, :, 2])
    center_stripe = (
        road_mask
        & (np.abs(xx - 0.50) < (0.012 + 0.020 * road_t))
        & ((np.floor(road_t * 10.0) % 2) == 0)
    )
    img[center_stripe] = [0.95, 0.80, 0.20]

    # Left crisp building facade + lit windows
    b1 = (xx >= 0.08) & (xx <= 0.36) & (yy >= 0.24) & (yy <= 0.62)
    img[b1] = [0.58, 0.60, 0.65]
    win_x = ((np.floor((xx - 0.10) * 40.0) % 2) == 0) & (xx >= 0.11) & (xx <= 0.33)
    win_y = ((np.floor((yy - 0.27) * 35.0) % 2) == 0) & (yy >= 0.27) & (yy <= 0.58)
    img[b1 & win_x & win_y] = [0.96, 0.88, 0.55]

    # Right high-contrast resolution test facade & color patches
    b2 = (xx >= 0.42) & (xx <= 0.66) & (yy >= 0.32) & (yy <= 0.60)
    img[b2] = [0.78, 0.42, 0.32]
    stripe_freq = 0.5 + 0.45 * np.sin(80.0 * xx)
    grating = (xx >= 0.45) & (xx <= 0.63) & (yy >= 0.35) & (yy <= 0.45)
    img[grating, 0] = stripe_freq[grating]
    img[grating, 1] = stripe_freq[grating]
    img[grating, 2] = stripe_freq[grating]

    # Foreground roadside sign (high-contrast edges for JPEG & blur inspection)
    sign = (xx >= 0.72) & (xx <= 0.90) & (yy >= 0.40) & (yy <= 0.56)
    img[sign] = [0.92, 0.94, 0.96]
    sign_inner = (xx >= 0.74) & (xx <= 0.88) & (yy >= 0.42) & (yy <= 0.54)
    img[sign_inner] = [0.85, 0.16, 0.18]
    cross_bar = (xx >= 0.76) & (xx <= 0.86) & (yy >= 0.465) & (yy <= 0.495)
    img[cross_bar] = [0.98, 0.98, 0.98]

    return np.rint(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def generate_demonstration_assets(output_dir: Path, *, seed: int = 42) -> list[Path]:
    """Generate individual degraded images and Matplotlib comparison figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    clean = make_demo_scene(size=256)
    saved: list[Path] = []

    saved.append(save_image(clean, output_dir / "01_original.png", overwrite=True))

    individual_specs: list[tuple[str, str, int, dict[str, object] | None]] = [
        ("02_gaussian_noise_s3.png", "gaussian_noise", 3, None),
        ("03_gaussian_blur_s3.png", "gaussian_blur", 3, None),
        ("04_motion_blur_s3.png", "motion_blur", 3, {"angle": 25.0}),
        ("05_low_light_s3.png", "low_light", 3, None),
        ("06_fog_s3.png", "fog", 3, None),
        ("07_rain_s3.png", "rain", 3, None),
        ("08_jpeg_compression_s4.png", "jpeg_compression", 4, None),
    ]
    for filename, corr_name, sev, params in individual_specs:
        degraded = registry.get(corr_name).apply(
            clean,
            severity=sev,
            seed=seed,
            params=params,
        )
        saved.append(save_image(degraded, output_dir / filename, overwrite=True))

    # Severity 1..5 sweep grid
    plot_severity_grid(
        clean,
        "gaussian_noise",
        severities=(1, 2, 3, 4, 5),
        seed=seed,
        title="DegradeLab Severity Progression: gaussian_noise (1 to 5)",
        output_path=output_dir / "09_severity_1_to_5_gaussian_noise.png",
        dpi=110,
        overwrite=True,
    )
    saved.append(output_dir / "09_severity_1_to_5_gaussian_noise.png")

    # Multi-corruption pipeline progression
    pipeline = DegradationPipeline(
        steps=[
            ("low_light", 2),
            CorruptionStepConfig(corruption="motion_blur", severity=2, params={"angle": 20.0}),
            ("sensor_noise", 2),
            ("jpeg_compression", 3),
        ],
        seed=seed,
        name="demo_night_capture",
    )
    plot_pipeline_steps(
        clean,
        pipeline,
        seed=seed,
        ncols=5,
        title="Multi-Step Pipeline: low_light -> motion_blur -> sensor_noise -> jpeg",
        output_path=output_dir / "10_pipeline_progression.png",
        dpi=110,
        overwrite=True,
    )
    saved.append(output_dir / "10_pipeline_progression.png")

    # Overview comparison grid (PNG + SVG for crisp README & doc rendering)
    overview_corruptions = [
        "gaussian_noise",
        "gaussian_blur",
        "motion_blur",
        "low_light",
        "fog",
        "rain",
        "jpeg_compression",
    ]
    for ext in ("png", "svg"):
        grid_path = output_dir / f"corruption_overview_grid.{ext}"
        plot_corruption_grid(
            clean,
            overview_corruptions,
            severity=3,
            seed=seed,
            ncols=4,
            title="DegradeLab Visual Overview (Clean vs. Severity-3 Corruptions, seed=42)",
            output_path=grid_path,
            dpi=110,
            overwrite=True,
        )
        saved.append(grid_path)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DegradeLab visual demonstrations.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory for generated visual assets (uses temp dir if omitted).",
    )
    args = parser.parse_args()

    if args.output_dir is not None:
        files = generate_demonstration_assets(args.output_dir)
        print(f"Generated {len(files)} demonstration files in {args.output_dir}")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            files = generate_demonstration_assets(Path(tmp))
            print(f"Generated {len(files)} demonstration files in temporary directory.")


if __name__ == "__main__":
    main()
