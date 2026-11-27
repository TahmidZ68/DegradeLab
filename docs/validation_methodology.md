# Validation & Evaluation Methodology

This document defines DegradeLab's numerical and statistical validation coverage, official ImageNet-C vs. custom-baseline metric terminology, and the documented scope and limitations of the synthetic CPU robustness demonstration.

---

## 1. Validation Coverage Breakdown

Zero-difference numerical claims are strictly scoped to deterministic corruptions verified against inline `hendrycks/robustness` formulas and must **not** be generalized across stochastic or DegradeLab-native implementations.

`degradelab.benchmarks.get_validation_coverage_report()` classifies every entry explicitly across four validation regimes:

1. **Exact Numerical Reference Validation (`MAE = 0.0`, `RMSE = 0.0`, `MaxAbsDiff = 0.0`, tolerance `<= 1e-6`):**
   - `imagenet_c_registry` (**6 deterministic entries**): `brightness` (HSV Value shift), `contrast`, `defocus_blur`, `zoom_blur`, `pixelate`, `jpeg_compression`.
   - `cifar_c_registry` (**1 deterministic entry**): `pixelate`.
   - Evaluated via `run_reference_validation_suite()` across 5 controlled image types (`uniform`, `gradient`, `natural_texture`, `grayscale`, `rgba`) and severities `1, 3, 5` in normalized `[0.0, 1.0]` `float64` intensities.
2. **Controlled Statistical & Algorithmic Validation (Stochastic Benchmark Entries):**
   - `imagenet_c_registry` (**4 stochastic entries**): `gaussian_noise`, `shot_noise`, `speckle_noise` *(validation split)*, `impulse_noise`.
   - `cifar_c_registry` (**1 stochastic entry**): `gaussian_noise`.
   - **RNG Difference:** DegradeLab replaces global MT19937 `np.random` with isolated `numpy.random.PCG64` `Generator` instances seeded deterministically per call. Pixelwise identity with an unseeded upstream `np.random` draw is therefore neither expected nor claimed.
   - **Controlled Validation Method (`run_stochastic_validation_suite()`):** Evaluates zero-mean / unclipped mid-gray uniform images (`256 x 256`, `value = 128`) and verifies empirical standard deviations against theoretical noise scales (`std`, $\sqrt{x_0 / c}$ for Poisson shot noise, $x_0 \cdot c$ for speckle noise) and empirical impulse fractions against target amount $c$, alongside deterministic seed repeatability and monotonic severity RMSE ordering.
3. **Parameter Schedule Comparison (`degradelab.registry`, 6 entries):**
   - `gaussian_noise`, `poisson_noise`, `speckle_noise`, `salt_and_pepper_noise`, `contrast`, `jpeg_compression`.
   - Identical core mathematical operators with DegradeLab-native severity tables intentionally distinct from benchmark schedules (deterministic `contrast` and `jpeg_compression` differences are also quantified numerically in `run_reference_validation_suite()`).
4. **Algorithmic Comparison Only (`degradelab.registry`, 11 entries):**
   - `impulse_noise`, `gaussian_blur`, `defocus_blur`, `motion_blur`, `zoom_blur`, `brightness`, `fog`, `snow`, `frost`, `pixelation`, `elastic_transform`.
   - Algorithm differs from `hendrycks/robustness` (for example RGB vs. HSV brightness, OpenCV `AREA+NEAREST` vs. PIL `BOX` pixelation, or pure OpenCV/procedural replacements for ImageMagick/`wand` and external frost assets); deterministic divergence for `brightness`, `defocus_blur`, `zoom_blur`, and `pixelation` is quantified numerically.
5. **No Numerical Benchmark Reference Validation (`degradelab.registry`, 17 entries):**
   - `sensor_noise`, `median_blur`, `low_light`, `gamma_distortion`, `overexposure`, `uneven_illumination`, `shadow_simulation`, `lens_flare`, `haze`, `rain`, `color_quantization`, `posterization`, `bit_depth_reduction`, `affine_transform`, `perspective_transform`, `random_occlusion`, `resolution_downscale`.
   - Verified internally for determinism, shape/dtype/channel preservation (including joint RGBA spatial warping), and severity monotonicity, with no external benchmark counterpart.

---

## 2. Classification Evaluation & Normalized Error Terminology

### Per-Condition Metrics (`degradelab.metrics.classification`)
- **Clean / Corrupted Accuracy:** $\text{Acc} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(\hat{y}_i = y_i)$
- **Error Rate:** $E = 1 - \text{Acc}$
- **Absolute Accuracy Drop:** $\Delta_{\text{abs}} = \text{Acc}_{\text{clean}} - \text{Acc}_{\text{corrupted}}$
- **Relative Accuracy Drop:** $\Delta_{\text{rel}} = \frac{\text{Acc}_{\text{clean}} - \text{Acc}_{\text{corrupted}}}{\text{Acc}_{\text{clean}}}$ (explicitly `None` / `null` when $\text{Acc}_{\text{clean}} = 0$)
- **Confusion Matrix & Macro/Weighted F1:** Exact classwise counts and one-vs-rest F1 aggregates.

### Strictly Separated Normalized Metrics

1. **Official ImageNet-C AlexNet mCE (`compute_official_imagenet_c_mce` -> `ImageNetCMCEResult`):**
   - Strictly restricted to the **15 primary ImageNet-C evaluation corruptions** across severities `1..5` normalized by published AlexNet error rates (`IMAGENET_C_ALEXNET_MEAN_ERRORS`, clean error `0.4355`).
   - Validation-set corruptions (`speckle_noise`, `gaussian_blur`, `spatter`, `saturate`) and incomplete primary subsets (by default) raise `EvaluationError`.
   - Formula:
     $$\text{CE}_c^{\text{ImageNet-C}} = \frac{\sum_{s=1}^{5} E_{s,c}^{\text{model}}}{5 \cdot \overline{E}_{c}^{\text{AlexNet}}}, \qquad \text{mCE} = \frac{1}{15} \sum_{c=1}^{15} \text{CE}_c^{\text{ImageNet-C}}$$
     $$\text{Relative CE}_c^{\text{ImageNet-C}} = \frac{\sum_{s=1}^{5} (E_{s,c}^{\text{model}} - E_{\text{clean}}^{\text{model}})}{5 \cdot (\overline{E}_{c}^{\text{AlexNet}} - E_{\text{clean}}^{\text{AlexNet}})}$$

2. **Custom Baseline-Normalized Error (`compute_mean_baseline_normalized_error` -> `BaselineNormalizedErrorResult`):**
   - Used whenever normalizing a model against an arbitrary baseline evaluated on the **same custom dataset** (`is_official_imagenet_c_mce = False`, `metric_scope = "custom_baseline"`).
   - Fields use explicit non-official names: `baseline_normalized_corruption_error`, `mean_baseline_normalized_error`, `baseline_relative_corruption_error`, and `mean_baseline_relative_error`, paired with explicit `baseline_name` and `evaluation_dataset` metadata.

3. **DegradeLab Aggregate Summary (`RobustnessAggregateSummary`):**
   - Reports raw accuracy and accuracy-drop means (`mean_corrupted_accuracy`, `mean_absolute_accuracy_drop`, `mean_relative_accuracy_drop`) without baseline normalization and is never labeled as `mCE`.

---

## 3. Synthetic CPU Infrastructure Experiment & Limitations

The runnable demonstration in [robustness_benchmark_experiment.py](file:///C:/Users/Md%20Tahmid%20Zoayed/.gemini/antigravity/scratch/degradelab/experiments/robustness_benchmark_experiment.py) is explicitly a **synthetic software infrastructure test** verifying deterministic split generation, isolated registry evaluation, and `BaselineNormalizedErrorResult` reporting on CPU. **It is not a real-world or official ImageNet-C robustness benchmark, and no general claims about CNN or baseline robustness may be drawn from its numbers.**

Key documented limitations:
1. **Small evaluation set:** Only `30` held-out evaluation images (`10` per class), causing quantized `1/30` accuracy steps and high finite-sample variance.
2. **Toy synthetic image distribution:** `3` grayscale sinusoidal pattern classes (`checker_pattern`, `horiz_pattern`, `vert_pattern`) at `32 x 32` resolution lack natural image statistics, multi-scale textures, and object semantics.
3. **Handcrafted gradient baseline:** `HandcraftedBaseline` uses uncalibrated finite-difference `(dx, dy)` thresholds tailored specifically to orthogonal sine stripes and cannot generalize outside this synthetic fixture.
4. **Minimal CNN model:** `TinyPatternCNN` is a tiny 2-layer CPU ConvNet trained for `120` gradient steps without regularization, data augmentation, or tuned inductive bias.
5. **Partial corruption selection:** Only `6` ImageNet-C-scheduled corruptions (`gaussian_noise`, `shot_noise`, `defocus_blur`, `contrast`, `jpeg_compression`, `pixelate`) are evaluated rather than all 15 primary ImageNet-C corruptions, and AlexNet denominators do not apply.
