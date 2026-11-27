# Reproducibility & Scientific Methodology Guide

Reproducibility is a core design contract of **DegradeLab**. This guide documents how DegradeLab isolates randomness, tracks provenance, replays experiments, and bounds what synthetic degradations can and cannot represent.

---

## 1. Deterministic Seed Hierarchy

DegradeLab **never** mutates or depends on global `numpy.random` or Python `random` state.

Instead, every stochastic operation uses an explicit `numpy.random.Generator` backed by `PCG64`, derived deterministically via SHA-256 (`degradelab.core.random.derive_seed`), which is independent of `PYTHONHASHSEED`:

```text
base_seed
 └── image_seed = SHA-256(base_seed : "image" : image_id)[:8 bytes]
      └── step_seed = SHA-256(base_seed : "image" : image_id : "step" : step_index : corruption_name)[:8 bytes]
           ├── apply_rng  = PCG64(step_seed)
           └── param_rng  = PCG64(SHA-256(step_seed : "params")[:8 bytes])
```

### Key Consequences
- **Discovery-order independence:** During dataset processing (`process_dataset`), `image_id` is the normalized POSIX relative path (`rel_path.as_posix()`), **not** the list index. Adding, removing, or reordering sibling files never alters the seed or degraded pixels of unchanged images.
- **Independent streams:** Changing `image_id`, `step_index`, or `corruption_name` produces statistically independent deterministic streams.
- **Explicit entropy recording:** When `seed=None`, DegradeLab draws OS entropy once via `SeedSequence`, creates the generator, and records the realized integer seed in `ProcessingMetadata.base_seed` and `DatasetManifest.base_seed`.

---

## 2. Provenance Metadata & Replaying Experiments

Every `apply_with_metadata`, `DegradationPipeline.apply_with_metadata`, `process_dataset`, and `EvaluationRunner.run` call records complete provenance:

- **Single image / pipeline (`ProcessingMetadata`):**
  - `image_id`, `original_shape`, `original_dtype`, `output_shape`, `output_dtype`
  - `base_seed`, `image_seed`, `library_version`, `timestamp_utc`
  - `pipeline_name`, `pipeline_config`
  - `transformations`: ordered list of `TransformationRecord` entries containing `step_index`, `corruption`, `category`, `severity`, **actual sampled `params`**, `seed`, and `schedule_type` (`"degradelab"`, `"benchmark_imagenet_c"`, `"benchmark_cifar_c"`, or `"experimental"`).
- **Datasets (`manifest.json` / `DatasetManifest`):**
  - Stores `base_seed`, serialized `pipeline_config`, per-entry `image_id`, `image_seed`, `status`, `transformations`, `error`, and `package_version`.
- **Evaluation (`evaluation_report.json` / `EvaluationReport`):**
  - Stores `experiment_config`, `preprocessing` settings, `base_seed`, `class_names`, `metric_definitions`, `methodology_notes`, `clean_baseline`, `conditions`, and `aggregate_summary`.

### Replaying a Single Image or Pipeline

```python
from degradelab import DegradationPipeline
from degradelab.utils.io import load_image
from degradelab.utils.metadata import load_metadata

meta = load_metadata("outputs/sample.meta.json")
pipeline = DegradationPipeline.from_config(meta.pipeline_config)
replayed = pipeline.apply(
    load_image("clean/sample.png"),
    seed=meta.base_seed,
    image_id=meta.image_id,
)
```

---

## 3. Numerical & Platform Caveats

While RNG streams are cross-platform deterministic given identical `base_seed` and `image_id`, bit-for-bit floating-point equality across **different** OS/CPU/library versions can vary slightly due to:
- Native SIMD / OpenCV (`cv2.GaussianBlur`, `cv2.resize`, `cv2.warpAffine`) and Pillow `libjpeg-turbo` implementations across platforms or library upgrades.
- Floating-point rounding differences in `float32` transcendentals (`np.power`, `np.exp`).

For strict bit-exact archival across machines, pin exact dependency versions and retain both generated images and `manifest.json` / `.meta.json` artifacts.

---

## 4. Scientific Methodology & System Boundaries

> **Important:** Synthetic image degradations are controlled experimental probes, **not** physically validated replacements for real-world environmental captures.

- **Distinguishing schedule regimes:**
  1. **DegradeLab-native (`schedule_type="degradelab"`):** Default `degradelab.registry` (`34` corruptions) and all `7` built-in YAML profiles (`is_approximation: true`). Designed for reproducible robustness exploration rather than exact external benchmark score replication.
  2. **Benchmark-compatible (`schedule_type="benchmark_imagenet_c"` / `"benchmark_cifar_c"`):** Isolated in `degradelab.benchmarks` (`imagenet_c_registry` covering `9` of `15` primary ImageNet-C corruptions + `1` validation corruption `speckle_noise`; `cifar_c_registry` covering `2` CIFAR-C entries). Exact numerical matching (`MAE <= 1e-6`) applies only to deterministic entries tested in [validation_methodology.md](validation_methodology.md).
  3. **Experimental (`schedule_type="experimental"`):** Reserved for custom research schedules.
- **Physical approximation status:** Simulated `rain`, `fog`, `snow`, `frost`, `shadow_simulation`, `lens_flare`, and `sensor_noise` are screen-space/2D approximations; real cameras involve RAW Bayer demosaicing, ISP tone mapping, 3D scene depth, and lens optics not simulated here.
- **What DegradeLab does NOT do:**
  - DegradeLab is **not** an image enhancement, denoising, or restoration model.
  - DegradeLab does **not** automatically train computer vision models or guarantee real-world deployment robustness.
  - Currently only **classification** evaluation (`ClassificationEvaluator` / `degradelab eval classification`) is fully implemented; detection, segmentation, and restoration exist only as extensible report/config contracts (`TaskType`).
  - PyTorch (`PyTorchClassificationAdapter`) and Torchvision (`load_torchvision_classifier`) integrations require optional `[torch]` installation; only CPU PyTorch evaluation is exercised in automated CI.
- **Metric hygiene:** Custom dataset baseline comparisons (`compute_mean_baseline_normalized_error`) must never be presented as official ImageNet-C `mCE` (`compute_official_imagenet_c_mce`), which requires all `15` primary ImageNet-C evaluation corruptions and published AlexNet reference denominators.

---

## 5. Research Protocol: Train/Test Separation & Leakage Prevention

To avoid optimistic robustness estimates or accidental data leakage when benchmarking vision models:

1. **Strictly separate training and evaluation splits:** Never run `EvaluationRunner` on images used to fit model weights or normalization statistics. Store clean training and held-out validation/test directories separately.
2. **Isolate training augmentations from test-time sweeps:** Keep training data augmentation independent of held-out evaluation corruptions and use independent random seeds (e.g., `seed_train` vs. `seed_eval`) when generating synthetic datasets.
3. **Evaluate clean vs. corrupted under identical preprocessing:** Always run clean baseline and degraded conditions through the same `PreprocessingConfig` (`target_size`, `color_mode`, `mean`, `std`, `channel_order`).
4. **Report per-corruption and per-severity curves alongside aggregates:** `mean_corrupted_accuracy` and `mCE` can mask catastrophic failure at severity `5` or collapse on a single corruption; archive `evaluation_report.json`, `conditions_summary.csv`, confusion matrices, and `manifest.json` together.
5. **Acknowledge synthetic dataset limitations:** Small or synthetic evaluation sets validate evaluation code paths, not out-of-distribution generalization on natural photography.
