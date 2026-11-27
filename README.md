# DegradeLab

**Controlled Image Degradation, Computer Vision Robustness Evaluation, and Benchmark Validation**

DegradeLab is an open-source Python toolkit for reproducible image degradation, computer vision robustness evaluation, dataset processing, and benchmark validation. It provides deterministic corruption pipelines, configurable degradation profiles, classification evaluation, and visualization tools for research in low-quality imaging environments.

---

## The Problem It Solves

Standard image augmentation libraries focus on stochastic training-time diversity rather than controlled, auditable test-time degradation. Evaluating how models behave under low-quality visual conditions requires:
- Standardized `1..5` severity schedules with explicit parameter validation.
- Per-image deterministic random streams that remain invariant to file discovery order and independent of global RNG state.
- Full provenance metadata recording exact sampled parameters, seeds, order of operations, and software versions.
- Clean separation between baseline evaluation, corruption evaluation, and training augmentation.

---

## Key Capabilities

- **34 Registered Corruptions Across 7 Categories** (`noise`, `blur`, `lighting`, `weather`, `digital`, `spatial`, `resolution`) with validated `1..5` severity schedules and joint RGBA geometric warping.
- **Composable Pipelines (`DegradationPipeline`):** Ordered execution in canonical `float32` `[0.0, 1.0]` precision, fixed or randomized parameter distributions (`uniform`, `randint`, `choice`), and JSON/YAML serialization.
- **7 Built-in Degradation Profiles:** Reusable YAML presets (`nighttime_surveillance`, `low_resolution_cctv`, `rainy_outdoor`, `foggy_environment`, `motion_blurred_camera`, `low_light_mobile`, `industrial_inspection`), explicitly labeled as controlled synthetic approximations.
- **Non-Destructive Dataset Processor:** Recursive image discovery (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`), directory/class-label preservation, atomic file replacement, overwrite protection, `--dry-run`, per-image failure isolation, and `manifest.json` generation.
- **Modular Robustness Evaluation:** Task-agnostic evaluator contracts (`ClassificationEvaluator`, `EvaluationRunner`), shared deterministic preprocessing, pure-NumPy classification metrics (accuracy, absolute/relative drop, confusion matrix, macro/weighted precision/recall/F1), JSON/CSV reports, and optional lazy-imported PyTorch/Torchvision integration.
- **Optional Publication Visualizations:** Headless Matplotlib (`FigureCanvasAgg`) comparison grids, severity sweeps, pipeline/profile diagrams, and multi-model evaluation charts exported to PNG and SVG.
- **Lightweight Core:** Core installation runs on CPU with **no hard dependency on PyTorch or Matplotlib**.

---

## Supported Corruption Categories (34 Total)

| Category | Count | Registered Corruptions |
| :--- | :---: | :--- |
| `noise` | 6 | `gaussian_noise`, `poisson_noise`, `salt_and_pepper_noise`, `impulse_noise`, `speckle_noise`, `sensor_noise` |
| `blur` | 5 | `gaussian_blur`, `motion_blur`, `defocus_blur`, `zoom_blur`, `median_blur` |
| `lighting` | 8 | `low_light`, `brightness`, `contrast`, `gamma_distortion`, `overexposure`, `uneven_illumination`, `shadow_simulation`, `lens_flare` |
| `weather` | 5 | `fog`, `haze`, `rain`, `snow`, `frost` |
| `digital` | 5 | `jpeg_compression`, `pixelation`, `color_quantization`, `posterization`, `bit_depth_reduction` |
| `spatial` | 4 | `affine_transform`, `perspective_transform`, `elastic_transform`, `random_occlusion` |
| `resolution` | 1 | `resolution_downscale` |

See [docs/corruptions.md](docs/corruptions.md) for mathematical descriptions, severity `1..5` schedules, references, and limitations.

---

## Architecture Overview

```text
degradelab/
├── core/            # BaseCorruption, CorruptionRegistry, DegradationPipeline, SeedManager, schemas
├── corruptions/     # 34 registered corruptions across 7 subpackages
├── profiles/        # YAML DegradationProfile loader/validator + 7 built-in presets
├── datasets/        # Non-destructive recursive dataset processor & manifest schema
├── evaluation/      # Task-agnostic Evaluator, ClassificationEvaluator, EvaluationRunner, JSON/CSV reports
├── metrics/         # Explicit NumPy classification, custom-baseline, and ImageNet-C AlexNet mCE metrics
├── benchmarks/      # Compatibility audit matrix, validation suites, ImageNet-C & CIFAR-C registries
├── integrations/    # Optional lazy-imported PyTorch & Torchvision adapters
├── visualization/   # Optional headless Matplotlib grids & evaluation report charts
├── cli/             # Typer + Rich CLI (`degradelab`)
└── utils/           # Atomic image/text I/O, JSON/YAML metadata, structured logging
```

---

## Installation

Core toolkit (Python 3.11+, no PyTorch or Matplotlib required):

```bash
pip install degradelab
```

Or from source in editable mode:

```bash
git clone https://github.com/TahmidZ68/DegradeLab.git
cd DegradeLab
python -m venv .venv
pip install -e .
```

### Optional Dependency Groups

```bash
pip install "degradelab[viz]"     # Matplotlib visualization support
pip install "degradelab[torch]"   # PyTorch & Torchvision adapters
pip install "degradelab[eval]"    # Pandas tabular helper extra
pip install "degradelab[all]"     # All optional runtime integrations
pip install -e ".[dev,viz]"       # Development, linting, typing, and tests
```

---

## Quick Start (Python API)

### 1. Single Corruption with Provenance

```python
from degradelab import registry
from degradelab.utils.io import load_image, save_image

image = load_image("clean.png")
corruption = registry.get("gaussian_noise")

result = corruption.apply_with_metadata(image, severity=3, seed=42, image_id="clean.png")
save_image(result.image, "degraded.png")
print(result.metadata.transformations[0].params)
```

### 2. Composable Pipeline

```python
from degradelab import CorruptionStepConfig, DegradationPipeline

pipeline = DegradationPipeline(
    steps=[
        ("low_light", 3),
        CorruptionStepConfig(
            corruption="motion_blur",
            severity=2,
            params={"angle": {"distribution": "uniform", "low": 0.0, "high": 180.0}},
        ),
        ("jpeg_compression", 4),
    ],
    seed=42,
)
result = pipeline.apply_with_metadata(image, image_id="frame_001")
```

### 3. Predefined YAML Profile

```python
from degradelab import DegradationPipeline, list_profiles

print(list_profiles())
pipeline = DegradationPipeline(profile="nighttime_surveillance", seed=42)
degraded = pipeline.apply(image, image_id="cam01_0001")
```

### 4. Dataset Processing

```python
from degradelab import DegradationPipeline
from degradelab.datasets import process_dataset

pipeline = DegradationPipeline(profile="low_resolution_cctv", seed=42)
manifest = process_dataset(
    input_dir="dataset/clean",
    output_dir="dataset/degraded_cctv",
    pipeline=pipeline,
    save_sidecar_metadata=True,
)
print(manifest.summary)
```

### 5. Classification Robustness Evaluation

```python
from degradelab.evaluation import (
    CallableClassificationAdapter,
    ClassificationExperimentConfig,
    EvaluationRunner,
    PreprocessingConfig,
)

# Any callable or PyTorchClassificationAdapter can be evaluated on CPU or CUDA
adapter = CallableClassificationAdapter(predict_fn, num_classes=10, name="baseline_cnn")
config = ClassificationExperimentConfig(
    experiment_name="baseline_robustness",
    dataset_dir="dataset/val",
    output_dir="runs/baseline_eval",
    seed=42,
    batch_size=32,
    preprocessing=PreprocessingConfig(target_size=(64, 64), channel_order="CHW"),
    corruptions=["gaussian_noise", "defocus_blur", "low_light"],
    severities=[1, 3, 5],
    profiles=["nighttime_surveillance"],
)
report = EvaluationRunner(config, adapter).run()
print(report.aggregate_summary)
```

### 6. Visualization (`degradelab[viz]`)

```python
from degradelab.visualization import (
    plot_accuracy_vs_severity,
    plot_evaluation_summary,
    plot_severity_grid,
)

plot_severity_grid(image, "sensor_noise", seed=42, output_path="figures/sensor_noise_grid.png")
plot_accuracy_vs_severity("runs/baseline_eval/evaluation_report.json", output_path="figures/acc.svg")
plot_evaluation_summary("runs/baseline_eval/evaluation_report.json", output_dir="figures/summary")
```

### 7. Benchmark Validation & Audit

```python
from degradelab.benchmarks import (
    get_compatibility_matrix,
    imagenet_c_registry,
    run_reference_validation_suite,
    run_stochastic_validation_suite,
)

matrix = get_compatibility_matrix()  # Audits all 34 native corruptions vs. Hendrycks et al. (2019)
det_records = run_reference_validation_suite(severities=(1, 3, 5))
stoch_records = run_stochastic_validation_suite(severities=(1,))
```

See [docs/visualization.md](docs/visualization.md), [docs/benchmark_compatibility.md](docs/benchmark_compatibility.md), [docs/validation_methodology.md](docs/validation_methodology.md), and the runnable scripts in [examples/](examples/).

---

## Command-Line Interface (`degradelab`)

```bash
degradelab --help
degradelab info
degradelab list corruptions
degradelab list profiles
degradelab profile inspect nighttime_surveillance

# Single image corruption
degradelab apply -i clean.png -o noisy.png -c gaussian_noise -s 3 --seed 42 --save-metadata

# Dataset processing with non-overwrite protection & manifest.json
degradelab dataset process -i ./dataset/clean -o ./dataset/degraded -p nighttime_surveillance --seed 42

# Dry-run preview and config validation
degradelab dataset process -i ./dataset/clean -o ./dataset/degraded -c motion_blur -s 3 --dry-run
degradelab validate my_profile.yaml

# Classification robustness evaluation
degradelab eval classification -d ./val -o ./reports -m python:model.py:build -c low_light -s 1,3,5
```

---

## Reproducibility

DegradeLab isolates randomness per `(base_seed, image_id, step_index, corruption_name)` using SHA-256 seed derivation and `numpy.random.PCG64`, ensuring identical outputs regardless of filesystem discovery order or `PYTHONHASHSEED`. Every image, dataset manifest, and evaluation report records exact seeds, parameter values, and package versions. See [docs/reproducibility.md](docs/reproducibility.md) for full details and cross-platform numerical caveats.

---

## Limitations & Scientific Caveats

1. **Synthetic approximations:** All corruptions and profiles are 2D/screen-space synthetic models, not physically validated camera ISP, RAW sensor, or 3D radiative transfer simulations.
2. **Schedule & metric separation:** DegradeLab-native schedules (`schedule_type="degradelab"`) are preserved separately from `imagenet_c_registry` (which implements 9 of the 15 primary ImageNet-C corruptions plus 1 validation corruption `speckle_noise`, excluding ImageMagick/`wand`/external-asset corruptions) and `cifar_c_registry` (2 entries). Official ImageNet-C `mCE` (`compute_official_imagenet_c_mce`) strictly requires all 15 primary corruptions and AlexNet normalization weights, whereas custom baselines use `compute_mean_baseline_normalized_error`.
3. **Sequential execution:** Dataset processing and evaluation run sequentially by default to prioritize determinism and simplicity before introducing parallel workers.
4. **Task scope:** Classification evaluation is implemented; `detection`, `segmentation`, and `restoration` are defined as extensible contracts for future releases.

---

## Roadmap

- Verified benchmark-compatible schedules and official evaluation protocols (CIFAR-10-C, CIFAR-100-C, Tiny-ImageNet-C).
- Optional deterministic parallel workers for large-scale dataset generation.
- Object detection and semantic segmentation evaluators using the extensible `EvaluationReport` schema.
- Baseline CNN / ResNet robustness training and evaluation experiments.

---

## Citation & Contributing

If you use DegradeLab in your research or engineering workflows, please cite the software using [CITATION.cff](CITATION.cff).

```bibtex
@software{degradelab_2026,
  title   = {DegradeLab: Controlled Image Degradation and Computer Vision Robustness Toolkit},
  author  = {Tahmid Zoayed},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/TahmidZ68/DegradeLab},
  license = {MIT}
}
```

Contributions are welcome—see [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Licensed under the [MIT License](LICENSE).
