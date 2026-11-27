# Benchmark Compatibility & Audit Matrix

This document records DegradeLab's formal compatibility audit against established corruption robustness benchmarks: **ImageNet-C**, **CIFAR-10-C**, and **CIFAR-100-C**.

---

## 1. Primary Reference Sources & ImageNet-C Structure

- **Paper:** Dan Hendrycks and Thomas G. Dietterich, *"Benchmarking Neural Network Robustness to Common Corruptions and Perturbations"*, ICLR 2019 (`arXiv:1903.12261`).
- **Official Repository:** `hendrycks/robustness` (`https://github.com/hendrycks/robustness`):
  - ImageNet-C generator: `ImageNet-C/imagenet_c/imagenet_c/corruptions.py`
  - CIFAR-10-C / CIFAR-100-C generator: `ImageNet-C/create_c/make_cifar_c.py`
- **Official ImageNet-C Split Structure:**
  - **15 Primary Evaluation Corruptions (`IMAGENET_C_PRIMARY_CORRUPTIONS`):**
    1. Noise: `gaussian_noise`, `shot_noise`, `impulse_noise`
    2. Blur: `defocus_blur`, `glass_blur`, `motion_blur`, `zoom_blur`
    3. Weather: `snow`, `frost`, `fog`, `brightness`
    4. Digital: `contrast`, `elastic_transform`, `pixelate`, `jpeg_compression`
  - **4 Additional Validation Corruptions (`IMAGENET_C_VALIDATION_CORRUPTIONS`, extra holdout split):**
    `speckle_noise`, `gaussian_blur`, `spatter`, `saturate`.
    These 4 corruptions are excluded from the 15-corruption official `mCE` average and have no AlexNet primary normalization weights in `IMAGENET_C_ALEXNET_MEAN_ERRORS`.
- **Reference Contracts Verified:**
  - **ImageNet-C:** `224 x 224` RGB `uint8` inputs normalized via `np.array(x) / 255.` (except PIL-native `jpeg_compression` and `pixelate`), severities `1..5`, fixed `c` schedules, and AlexNet top-1 normalization denominators (`IMAGENET_C_ALEXNET_MEAN_ERRORS`, clean top-1 error `0.4355`).
  - **CIFAR-10-C / CIFAR-100-C:** `32 x 32` RGB `uint8` inputs with dataset-specific milder schedules (e.g., `gaussian_noise` `[0.04, 0.06, 0.08, 0.09, 0.10]` vs ImageNet-C `[0.08, 0.12, 0.18, 0.26, 0.38]`).

---

## 2. Schedule Separation Policy

DegradeLab strictly separates:
1. **`schedule_type="degradelab"`** (`degradelab.registry`, 34 corruptions): DegradeLab-native schedules preserved untouched for backward compatibility across Phases 1–7.
2. **`schedule_type="benchmark_imagenet_c"`** (`degradelab.benchmarks.imagenet_c_registry`, 10 corruptions): Reference-compatible ImageNet-C implementations verified against `corruptions.py` (**9 of the 15 primary evaluation corruptions plus 1 validation corruption: `speckle_noise`**). This registry does **not** implement all 15 primary ImageNet-C corruptions.
3. **`schedule_type="benchmark_cifar_c"`** (`degradelab.benchmarks.cifar_c_registry`, 2 corruptions): Reference-compatible CIFAR-C implementations verified against `make_cifar_c.py`.
4. **`schedule_type="experimental"`**: Reserved for custom/experimental research schedules.

---

## 3. Compatibility Matrix: DegradeLab-Native Corruptions (34 Audited)

| DegradeLab Corruption | Reference Benchmark Corruption | Algorithm Similarity | Parameter Schedule Similarity | Implementation Differences | Compatibility Status | Evidence & References |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `gaussian_noise` | ImageNet-C (Primary) & CIFAR-10-C `gaussian_noise` | Identical additive `N(0, std^2)` clipped to `[0, 1]` | `[0.02..0.24]` vs ImageNet-C `[0.08..0.38]` & CIFAR-C `[0.04..0.10]` | Different `std` table; isolated PCG64 RNG | Algorithmically similar but parameter-incompatible | `hendrycks/robustness` `corruptions.py`, `make_cifar_c.py` |
| `poisson_noise` | ImageNet-C (Primary) `shot_noise` | Identical `Poisson(x * c) / c` clipped to `[0, 1]` | `[250..8]` vs ImageNet-C `[60, 25, 12, 5, 3]` | Different photon-scale table | Algorithmically similar but parameter-incompatible | `hendrycks/robustness` `corruptions.py` |
| `speckle_noise` | **ImageNet-C Validation (Extra)** `speckle_noise` *(not primary 15)* | Identical `x + x * N(0, std^2)` clipped to `[0, 1]` | `[0.06..0.42]` vs ImageNet-C `[0.15, 0.20, 0.35, 0.45, 0.60]` | Validation corruption in `hendrycks/robustness`; different `std` table & PCG64 RNG | Algorithmically similar but parameter-incompatible | `hendrycks/robustness` `corruptions.py` |
| `salt_and_pepper_noise` | ImageNet-C (Primary) `impulse_noise` | Same `{0, 1}` bipolar spikes when `per_channel=True` | `[0.005..0.120]` (`per_channel=False`) vs `[0.03..0.27]` per-channel | ImageNet-C uses `skimage` `mode='s&p'` per-channel | Algorithmically similar but parameter-incompatible | `hendrycks/robustness` `corruptions.py` |
| `impulse_noise` | ImageNet-C (Primary) `impulse_noise` | Differs: `Uniform[0, 1]` vs `{0, 1}` S&P | `[0.01..0.20]` vs `[0.03..0.27]` | Random-valued impulse model vs binary S&P | Conceptually related but implementation differs | `hendrycks/robustness` `corruptions.py` |
| `sensor_noise` | None | N/A | DegradeLab composite shot+read+FPN | Models heteroscedastic + column FPN noise | No direct benchmark equivalent | Foi et al. (2008) concept |
| `gaussian_blur` | **ImageNet-C Validation (Extra)** `gaussian_blur` *(not primary 15)* | Both isotropic 2D Gaussian blur | `[0.8..6.0]` vs `[1, 2, 3, 4, 6]` | Validation corruption in `hendrycks/robustness`; OpenCV `BORDER_REFLECT_101` vs `skimage` nearest (`truncate=4`) | Conceptually related but implementation differs | `hendrycks/robustness` `corruptions.py` |
| `defocus_blur` | ImageNet-C (Primary) `defocus_blur` | Both circular disk PSF + `cv2.filter2D` | `[1.5..8.5]` vs `[(3,0.1)..(10,0.5)]` | Kernel support sizing & `alias_sigma` differ | Conceptually related but implementation differs | `hendrycks/robustness` `corruptions.py` |
| `motion_blur` | ImageNet-C (Primary) & CIFAR-10-C `motion_blur` | Both directional linear blur | `kernel_size` `[5..35]` vs ImageMagick `(radius, sigma)` | Pure OpenCV PSF vs ImageMagick/`wand` | Conceptually related but implementation differs | `hendrycks/robustness` `corruptions.py`, `make_cifar_c.py` |
| `zoom_blur` | ImageNet-C (Primary) `zoom_blur` | Both average center-cropped zoomed views | `max_zoom` `[1.08..1.46]` vs `np.arange` steps | `cv2.resize` vs `scipy.ndimage.zoom(order=1)` | Conceptually related but implementation differs | `hendrycks/robustness` `corruptions.py` |
| `median_blur` | None | N/A | `[3..13]` odd kernels | Non-linear spatial median filter | No direct benchmark equivalent | Standard image processing |
| `brightness` | ImageNet-C (Primary) `brightness` | Both additive brightness shift | `[0.08..0.44]` vs `[0.1..0.5]` | RGB shift vs HSV Value-channel shift | Conceptually related but implementation differs | `hendrycks/robustness` `corruptions.py` |
| `contrast` | ImageNet-C (Primary) `contrast` | Identical `(x - mean) * c + mean` | `[0.80..0.20]` vs `[0.4, 0.3, 0.2, 0.1, 0.05]` | Only `factor` table differs (`pivot_mode='mean'`) | Algorithmically similar but parameter-incompatible | `hendrycks/robustness` `corruptions.py` |
| `low_light`, `gamma_distortion`, `overexposure`, `uneven_illumination`, `shadow_simulation`, `lens_flare` | None | N/A | DegradeLab-native schedules | Synthetic photometric & lighting approximations | No direct benchmark equivalent | DegradeLab-native |
| `fog` | ImageNet-C (Primary) & CIFAR-10-C `fog` | Both spatial veiling mist | Density `[0.18..0.82]` vs plasma weights | Multi-scale cubic mist vs `plasma_fractal` | Conceptually related but implementation differs | `hendrycks/robustness` `corruptions.py`, `make_cifar_c.py` |
| `snow` | ImageNet-C (Primary) & CIFAR-10-C `snow` | Both falling flakes + veil | Density/veil vs 7-tuple + `wand` | OpenCV PSF vs ImageMagick/`wand` | Conceptually related but implementation differs | `hendrycks/robustness` `corruptions.py`, `make_cifar_c.py` |
| `frost` | ImageNet-C (Primary) & CIFAR-10-C `frost` | Both crystalline frost overlay | Procedural crystal field vs asset PNGs | Procedural noise vs `frost1..6.png` assets | Conceptually related but implementation differs | `hendrycks/robustness` `corruptions.py`, `make_cifar_c.py` |
| `haze`, `rain` | None | N/A | DegradeLab-native schedules | Koschmieder vertical haze; slanted rain streaks | No direct benchmark equivalent | DegradeLab-native |
| `jpeg_compression` | ImageNet-C (Primary) & CIFAR-10-C `jpeg_compression` | Identical PIL JPEG `BytesIO` roundtrip | `[75, 55, 35, 20, 10]` vs `[25, 18, 15, 10, 7]` | Only quality schedule differs | Algorithmically similar but parameter-incompatible | `hendrycks/robustness` `corruptions.py` |
| `pixelation` | ImageNet-C (Primary) & CIFAR-10-C `pixelate` | Both block down/upsampling | Integer `block_size` vs fractional `[0.6..0.25]`/`[0.95..0.65]` | OpenCV `AREA+NEAREST` vs `PIL.Image.Resampling.BOX` | Conceptually related but implementation differs | `hendrycks/robustness` `corruptions.py`, `make_cifar_c.py` |
| `color_quantization`, `posterization`, `bit_depth_reduction` | None | N/A | DegradeLab-native schedules | Digital quantization/posterization/bit-depth | No direct benchmark equivalent | DegradeLab-native |
| `elastic_transform` | ImageNet-C (Primary) & CIFAR-10-C `elastic_transform` | Both Gaussian-smoothed random displacement warps | Relative `alpha_frac`/`sigma_frac` vs fixed `244`-px (`224` typo) / `32`-px tables | `cv2.remap` (with joint RGBA alpha) vs `map_coordinates` | Conceptually related but implementation differs | `hendrycks/robustness` `corruptions.py`, `make_cifar_c.py` |
| `affine_transform`, `perspective_transform`, `random_occlusion` | None | N/A | DegradeLab-native schedules | Geometric warps (joint RGBA) & rectangular occlusion | No direct benchmark equivalent | DegradeLab-native |
| `resolution_downscale` | None | N/A | DegradeLab `[0.75..0.15]` | `INTER_AREA` + `INTER_LINEAR` (distinct from PIL `BOX`) | No direct benchmark equivalent | DegradeLab-native |

---

## 4. Reference-Compatible Benchmark Registries

Dedicated reference implementations are exposed separately without modifying `degradelab.registry`:

- **`degradelab.benchmarks.imagenet_c_registry`** (`schedule_type="benchmark_imagenet_c"`, **10 entries total**):
  - **9 of the 15 Primary Evaluation Corruptions:** `gaussian_noise`, `shot_noise`, `impulse_noise`, `defocus_blur`, `zoom_blur`, `brightness`, `contrast`, `pixelate`, `jpeg_compression`.
  - **1 ImageNet-C Validation Corruption (Extra Set):** `speckle_noise` *(not included in the 15 primary evaluation corruptions or official primary mCE).*
- **`degradelab.benchmarks.cifar_c_registry`** (`schedule_type="benchmark_cifar_c"`, **2 entries**):
  `gaussian_noise`, `pixelate`.

### Explicit Exclusions (Why All 15 Primary Corruptions Are Not Re-Implemented)
- **6 Omitted Primary ImageNet-C Corruptions:** `motion_blur` and `snow` (require ImageMagick/`wand`), `frost` (requires external `frost1..6.png` photo assets), `fog` (diamond-square `plasma_fractal`), `glass_blur` (low-level Numba/nested pixel-swap loop), and `elastic_transform` (upstream `244`-for-`224` constant quirk).
- **3 Omitted Validation Corruptions:** `gaussian_blur`, `spatter`, `saturate`.
- Official full 15-corruption `mCE` evaluation on ImageNet must use reference ImageNet-C generators for the omitted 6 primary corruptions; `compute_official_imagenet_c_mce` strictly rejects incomplete subsets by default (`require_all_primary_corruptions=True`) and rejects validation-set corruptions like `speckle_noise`.
- All 7 YAML profiles in `degradelab/profiles/presets/` remain synthetic approximations (`is_approximation: true`) and are not benchmark protocols.
