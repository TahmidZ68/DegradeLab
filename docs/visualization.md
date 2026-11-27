# Visualization Guide

DegradeLab provides an optional Matplotlib-based visualization module (`degradelab.visualization`) for inspecting individual degradations, multi-step pipelines, YAML profiles, and classification evaluation reports.

## Installation

Matplotlib is **optional** and not required by core DegradeLab. Install from GitHub with the `[viz]` extra (or from a local clone):

```bash
python -m pip install "degradelab[viz] @ git+https://github.com/TahmidZ68/DegradeLab.git"
# Or in a local source checkout:
python -m pip install -e ".[viz]"
```

*(Note: PyPI publication is not yet available.)*

Attempting to call visualization functions without Matplotlib installed raises `OptionalDependencyError` with installation instructions.

---

## Image, Pipeline, and Profile Figures

All image visualization functions preserve source arrays without mutation, support both RGB and grayscale inputs, and export publication-quality PNG or SVG figures atomically (`overwrite=False` by default).

```python
from degradelab import DegradationPipeline, registry
from degradelab.visualization import (
    plot_comparison,
    plot_corruption_grid,
    plot_pipeline_steps,
    plot_profile,
    plot_severity_grid,
)

# 1. Side-by-side comparison
degraded = registry.get("defocus_blur").apply(image, severity=4, seed=42)
plot_comparison(
    image,
    degraded,
    degraded_label="Defocus Blur (s=4)",
    output_path="figures/comparison.png",
)

# 2. Severity 1-5 sweep
plot_severity_grid(
    image,
    "sensor_noise",
    seed=42,
    output_path="figures/sensor_noise_sweep.svg",
)

# 3. Multiple corruptions at fixed severity
plot_corruption_grid(
    image,
    ["gaussian_noise", "defocus_blur", "fog", "pixelation", "elastic_transform"],
    severity=3,
    seed=42,
    output_path="figures/corruption_grid.png",
)

# 4. Pipeline progression and YAML profile steps
pipeline = DegradationPipeline([("low_light", 3), ("sensor_noise", 2), ("jpeg_compression", 4)], seed=42)
plot_pipeline_steps(image, pipeline, output_path="figures/pipeline_steps.png")
plot_profile(image, "nighttime_surveillance", output_path="figures/nighttime_profile.png")
```

---

## Evaluation Report Charts

Visualization helpers consume `EvaluationReport` objects or saved `evaluation_report.json` files directly without recalculating or modifying reported metrics.

```python
from degradelab.visualization import (
    plot_accuracy_vs_severity,
    plot_clean_vs_corrupted,
    plot_confusion_matrix,
    plot_evaluation_summary,
    plot_per_corruption_comparison,
)

# Compare multiple models from saved JSON reports
reports = {
    "Clean-Trained CNN": "runs/baseline/evaluation_report.json",
    "Augmented CNN": "runs/augmented/evaluation_report.json",
}

plot_accuracy_vs_severity(reports, output_path="figures/acc_vs_severity.png")
plot_per_corruption_comparison(reports, metric="accuracy", output_path="figures/per_corruption.svg")
plot_clean_vs_corrupted(reports, output_path="figures/clean_vs_corrupted.png")

# Inspect confusion matrix for a specific condition
plot_confusion_matrix(
    "runs/baseline/evaluation_report.json",
    condition_id="low_light_s5",
    normalize=True,
    output_path="figures/cm_low_light_s5.png",
)

# Export a full chart suite in PNG and SVG
summary = plot_evaluation_summary(
    "runs/baseline/evaluation_report.json",
    output_dir="figures/baseline_summary",
    formats=("png", "svg"),
    overwrite=True,
)
print(summary.saved_paths)
```
