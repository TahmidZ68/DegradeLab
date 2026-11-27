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
  - `transformations`: ordered list of `TransformationRecord` entries containing `step_index`, `corruption`, `category`, `severity`, **actual sampled `params`**, `seed`, and `schedule_type` (`"degradelab"`).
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

## 4. Scientific Methodology Note

> **Important:** Synthetic image degradations are controlled experimental probes, **not** physically validated replacements for real-world environmental captures.

- **Approximation status:** All 34 built-in corruptions and all 7 YAML profiles (`is_approximation: true`) are screen-space/2D mathematical approximations. Real cameras involve RAW Bayer demosaicing, ISP tone mapping, 3D scene depth, lens optical aberrations, and sensor-specific thermal/readout physics not modeled here.
- **No unverified benchmark claims:** DegradeLab uses `schedule_type="degradelab"` schedules and reports `benchmark_compatible: false` in evaluation reports. Do not report DegradeLab aggregate accuracy drops as ImageNet-C or CIFAR-10-C `mCE` scores without implementing and validating the exact reference protocol.
- **Clean vs. corrupted separation:** Evaluation protocols must keep training augmentation strictly separate from test-time corruption sweeps and apply identical preprocessing (`PreprocessingConfig`) to clean and degraded samples.
