# Changelog

All notable changes to **DegradeLab** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-27

### Added
- **Core engine (`degradelab.core`):** `BaseCorruption` contract, central `CorruptionRegistry`, Pydantic config/metadata validation, deterministic SHA-256 `SeedManager` + isolated `PCG64` RNG streams, and canonical `[0.0, 1.0]` `float32` normalization preserving RGB, grayscale, and RGBA formats.
- **Corruption library (34 corruptions across 7 categories):**
  - Noise: `gaussian_noise`, `poisson_noise`, `salt_and_pepper_noise`, `impulse_noise`, `speckle_noise`, `sensor_noise`
  - Blur: `gaussian_blur`, `motion_blur`, `defocus_blur`, `zoom_blur`, `median_blur`
  - Lighting: `low_light`, `brightness`, `contrast`, `gamma_distortion`, `overexposure`, `uneven_illumination`, `shadow_simulation`, `lens_flare`
  - Weather: `fog`, `haze`, `rain`, `snow`, `frost`
  - Digital: `jpeg_compression`, `pixelation`, `color_quantization`, `posterization`, `bit_depth_reduction`
  - Spatial: `affine_transform`, `perspective_transform`, `elastic_transform`, `random_occlusion` (with joint RGBA geometric warping for `affine_transform`, `perspective_transform`, and `elastic_transform`)
  - Resolution: `resolution_downscale`
- **Pipeline & YAML profiles (`degradelab.profiles`):** `DegradationPipeline` with fixed/randomized parameter specs, JSON/YAML serialization, and 7 built-in synthetic degradation profiles (`nighttime_surveillance`, `low_resolution_cctv`, `rainy_outdoor`, `foggy_environment`, `motion_blurred_camera`, `low_light_mobile`, `industrial_inspection`).
- **Dataset processor (`degradelab.datasets`):** Non-destructive recursive processing preserving directory/class layouts, discovery-order-independent seeding via relative `image_id`, atomic writes, dry-run/overwrite protection, and machine-readable `manifest.json`.
- **CLI (`degradelab`):** Typer + Rich commands for `list`, `apply`, `profile`, `dataset`, `eval classification`, `validate`, and `info`.
- **Evaluation & metrics (`degradelab.evaluation`, `degradelab.metrics`, `degradelab.integrations`):** Classification robustness metrics, task-agnostic evaluation contracts, deterministic shared preprocessing, `EvaluationRunner` with JSON/CSV exports, and optional lazy-imported PyTorch/Torchvision integration.
- **Visualization (`degradelab.visualization`):** Optional headless Matplotlib (`FigureCanvasAgg`) plotting for comparison grids, severity sweeps, pipelines, profiles, and Phase 5 evaluation reports.
- **Benchmark validation & audit (`degradelab.benchmarks`, `degradelab.metrics`):** Compatibility audit matrix across all 34 native corruptions vs. `hendrycks/robustness` (ImageNet-C primary vs. extra validation splits and CIFAR-C), isolated `imagenet_c_registry` (9 of 15 primary + 1 validation `speckle_noise`) and `cifar_c_registry` (2 entries), deterministic & stochastic distributional validation helpers, strict separation between `compute_official_imagenet_c_mce` and custom baseline ratios (`compute_mean_baseline_normalized_error`), plus [benchmark_compatibility.md](docs/benchmark_compatibility.md) and [validation_methodology.md](docs/validation_methodology.md).
- **Documentation, quickstart & visual demonstrations:** Rewritten user-focused `README.md` (with GitHub installation, troubleshooting, and visual comparison grid), [docs/quickstart.md](docs/quickstart.md), reproducible demonstration assets in `docs/demo-assets/` generated via `examples/08_visual_demonstration.py`, CLI/I/O error hardening (paths with spaces, Rich markup escaping, explicit directory/extension/permission handling), `CITATION.cff`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, and GitHub Actions CI.
