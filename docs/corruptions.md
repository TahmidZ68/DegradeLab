# DegradeLab Corruption Catalog & Severity Schedules

DegradeLab currently registers **34 deterministic/seeded corruptions** across **7 categories** (`noise`, `blur`, `lighting`, `weather`, `digital`, `spatial`, `resolution`).

> **Benchmark Compatibility & Scope Notice:** The `34` built-in corruptions in `degradelab.registry` use `schedule_type="degradelab"` parameter schedules and are controlled 2D/screen-space synthetic approximations—not physically validated camera ISP or radiative transfer simulations. Dedicated reference-compatible implementations for verified ImageNet-C (`9` of `15` primary evaluation corruptions plus `1` validation corruption `speckle_noise`) and CIFAR-10-C/CIFAR-100-C (`2` entries) schedules are isolated in `degradelab.benchmarks`. See [benchmark_compatibility.md](benchmark_compatibility.md) and [validation_methodology.md](validation_methodology.md) for exact compatibility classifications and numerical validation scope.

---

## Core Input & Provenance Contracts

- Input arrays (`uint8`, `uint16`, `float32`, `float64`) are normalized internally to `float32` in `[0.0, 1.0]` with RGB channel order.
- Supported shapes: `(H, W)`, `(H, W, 1)`, `(H, W, 3)` RGB, and `(H, W, 4)` RGBA (for photometric/noise/blur/digital/weather corruptions, alpha is preserved untouched; for geometric warps `affine_transform`, `perspective_transform`, and `elastic_transform`, alpha undergoes the exact same geometric transformation and interpolation as RGB).
- Severity is strictly an integer in `1..5`.
- Every stochastic corruption uses an isolated `numpy.random.Generator` (`PCG64`) without mutating global RNG state, and records exact resolved parameters and seeds in `ProcessingMetadata`.

---

## 1. Noise (`category="noise"`)

| Name | Model / Mathematical Basis | Severity 1 -> 5 Parameters | Limitations |
| :--- | :--- | :--- | :--- |
| `gaussian_noise` | Additive $I' = \text{clip}(I + \mathcal{N}(\mu, \sigma^2), 0, 1)$ | `std`: `0.02, 0.05, 0.09, 0.15, 0.24` | Signal-independent; approximates thermal read noise only. |
| `poisson_noise` | Shot noise $I' = \text{clip}(\text{Poisson}(\lambda I)/\lambda, 0, 1)$ | `peak_photons`: `250, 100, 45, 20, 8` | Assumes sRGB intensities are proportional to linear irradiance. |
| `salt_and_pepper_noise` | Bipolar $\{0, 1\}$ impulses at rate `amount` | `amount`: `0.005, 0.015, 0.035, 0.070, 0.120` | Models extreme dead/saturated pixel dropouts, not analog noise. |
| `impulse_noise` | Random-valued $\mathcal{U}(0, 1)$ spikes at `rate` | `rate`: `0.01, 0.03, 0.06, 0.12, 0.20` | Per-channel spikes by default (`per_channel=True`). |
| `speckle_noise` | Multiplicative $I' = \text{clip}(I + I \cdot \mathcal{N}(0, \sigma^2), 0, 1)$ | `std`: `0.06, 0.12, 0.20, 0.30, 0.42` | Zero-signal pixels remain unaffected. |
| `sensor_noise` | Composite Poisson shot + Gaussian read + column FPN | `peak_photons`: `220..12`, `read_std`: `0.01..0.10`, `fpn_std`: `0.003..0.024` | Synthetic sRGB approximation; does not simulate RAW Bayer demosaicing. |

---

## 2. Blur (`category="blur"`)

| Name | Model / Mathematical Basis | Severity 1 -> 5 Parameters | Limitations |
| :--- | :--- | :--- | :--- |
| `gaussian_blur` | Isotropic 2D Gaussian low-pass filter (`BORDER_REFLECT_101`) | `sigma`: `0.8, 1.5, 2.5, 4.0, 6.0` | Spatially invariant; lacks depth-dependent blur. |
| `motion_blur` | Rotated linear PSF kernel (`kernel_size x kernel_size`) | `kernel_size`: `5, 9, 15, 23, 35` (`angle` random or fixed) | Assumes uniform linear camera/object translation. |
| `defocus_blur` | Anti-aliased circular disk (pillbox) PSF | `radius`: `1.5, 2.5, 4.0, 6.0, 8.5` | Spatially uniform; does not model depth-of-field bokeh falloff. |
| `zoom_blur` | Mean of center-cropped radial magnifications `[1.0, max_zoom]` | `max_zoom`: `1.08, 1.15, 1.24, 1.34, 1.46` | Centered optical axis; ignores off-center optical zoom centers. |
| `median_blur` | Non-linear 2D spatial median filter (`scipy.ndimage.median_filter`) | `kernel_size`: `3, 5, 7, 9, 13` | Computationally heavier than linear separable blurs on large kernels. |

---

## 3. Lighting (`category="lighting"`)

| Name | Model / Mathematical Basis | Severity 1 -> 5 Parameters | Limitations |
| :--- | :--- | :--- | :--- |
| `low_light` | Power compression + scaling $\text{clip}(I^\gamma \cdot \alpha, 0, 1)$ | `exposure_factor`: `0.75..0.14`, `gamma`: `1.10..2.00` | Photometric sRGB curve; pair with `sensor_noise` for low-light noise. |
| `brightness` | Additive shift $\text{clip}(I + \Delta, 0, 1)$ (`brighten`/`darken`/`random`/`signed`) | `delta`: `0.08, 0.16, 0.24, 0.34, 0.44` | Clips saturated highlights/shadows cleanly to `[0, 1]`. |
| `contrast` | Linear contrast scaling $(I - \mu) \cdot f + \mu$ | `factor`: `0.80, 0.65, 0.50, 0.35, 0.20` | Uniform global contrast scaling. |
| `gamma_distortion` | Non-linear tone curve $I^\gamma$ | `gamma`: `1.25, 1.55, 1.90, 2.35, 2.90` | Operates directly on normalized pixel values. |
| `overexposure` | Linear highlight gain + Gaussian excess bloom glow | `gain`: `1.25..2.90`, `bloom_strength`: `0.10..0.50` | Approximates sensor clipping without raw HDR dynamic range. |
| `uneven_illumination` | Directional plane + off-center radial attenuation field | `strength`: `0.20, 0.35, 0.50, 0.65, 0.80` | Smooth 2D illumination gradient; ignores 3D scene geometry. |
| `shadow_simulation` | Soft-feathered randomized geometric half-plane shadow | `opacity`: `0.25..0.80`, `coverage`: `0.35..0.65` | 2D screen-space shadow; does not follow object contours. |
| `lens_flare` | Veiling glare + 6-ray starburst + optical-axis ghost discs | `intensity`: `0.20..0.85`, `num_ghosts`: `2..6` | Synthetic screen-space approximation; not ray-traced lens optics. |

---

## 4. Weather & Atmospheric Effects (`category="weather"`)

| Name | Model / Mathematical Basis | Severity 1 -> 5 Parameters | Limitations |
| :--- | :--- | :--- | :--- |
| `fog` | Koschmieder-inspired blend $I \cdot t + A(1 - t)$ with multi-scale mist field | `density`: `0.18..0.82`, `airlight`: `0.85..0.92` | Depth-agnostic 2D mist field (no depth map). |
| `haze` | Vertical gradient scattering with cool-gray airlight `[0.82, 0.86, 0.92]` | `strength`: `0.16, 0.30, 0.45, 0.62, 0.78` | Assumes horizon/distance lies toward the top of the frame. |
| `rain` | Slanted directional streaks (`_build_motion_kernel`) + veiling haze | `drop_density`: `0.004..0.038`, `streak_length`: `11..35` | Screen-space streaks; does not model wet-surface reflections. |
| `snow` | Blurred falling snow particles + bright winter veil | `flake_density`: `0.004..0.040`, `veil`: `0.06..0.36` | Procedural particles without depth layering. |
| `frost` | Gaussian scene scatter + multi-scale crystalline frost film | `opacity`: `0.18..0.80`, `blur_sigma`: `0.8..2.8` | Procedural frost texture rather than scanned ice templates. |

---

## 5. Digital (`category="digital"`)

| Name | Model / Mathematical Basis | Severity 1 -> 5 Parameters | Limitations |
| :--- | :--- | :--- | :--- |
| `jpeg_compression` | In-memory PIL JPEG encode/decode roundtrip | `quality`: `75, 55, 35, 20, 10` | Uses Pillow default 4:2:0 chroma subsampling on RGB. |
| `pixelation` | `INTER_AREA` downscale by `block_size` + `INTER_NEAREST` upscale | `block_size`: `2, 4, 6, 8, 12` | Effective grid may round slightly when image dimensions aren't divisible. |
| `color_quantization` | PIL `MEDIANCUT` palette quantization (uniform binning on grayscale) | `num_colors`: `64, 32, 16, 8, 4` | No Floyd-Steinberg dithering (`Dither.NONE`) for deterministic banding. |
| `posterization` | Uniform per-channel rounding to `levels` discrete tones | `levels`: `24, 12, 6, 4, 2` | Independent per-channel quantization. |
| `bit_depth_reduction` | Quantize to `2**bits` levels per channel with optional TPDF dither | `bits`: `6, 5, 4, 3, 2` (`dither=False`) | Models uniform linear ADC truncation. |

---

## 6. Spatial (`category="spatial"`)

| Name | Model / Mathematical Basis | Severity 1 -> 5 Parameters | Limitations |
| :--- | :--- | :--- | :--- |
| `affine_transform` | Randomized bounded rotation, shift, scale, and shear (`cv2.warpAffine`) | `max_rotation_deg`: `4..35`, `max_translate_frac`: `0.03..0.20` | Defaults to `border_mode="reflect"` to avoid black-border classification shortcuts. |
| `perspective_transform` | Projective homography from perturbed image corners (`cv2.warpPerspective`) | `distortion_scale`: `0.05, 0.10, 0.16, 0.23, 0.30` | Bounded to avoid degenerate inverted quads. |
| `elastic_transform` | Gaussian-smoothed random displacement grid + `cv2.remap` (Simard et al. 2003) | `alpha_frac`: `0.08..0.58`, `sigma_frac`: `0.08..0.06` | Relative-to-image-size scaling ensures resolution invariance. |
| `random_occlusion` | Randomized rectangular patches (`fill_mode`: `black`/`mean`/`random`/`noise`) | `num_patches`: `1..3`, `area_fraction`: `0.04..0.16` | Unaware of object bounding boxes; may occlude background or foreground. |

---

## 7. Resolution (`category="resolution"`)

| Name | Model / Mathematical Basis | Severity 1 -> 5 Parameters | Limitations |
| :--- | :--- | :--- | :--- |
| `resolution_downscale` | `INTER_AREA` downscale by `scale_factor`, optional `INTER_LINEAR` upscale | `scale_factor`: `0.75, 0.55, 0.40, 0.25, 0.15` | Very small images clamp downscaled size to at least `1x1`. |

---

## Example Usage

```python
from degradelab import DegradationPipeline, registry

# Single corruption with explicit seed and parameter override
noise = registry.get("sensor_noise")
result = noise.apply_with_metadata(image, severity=3, seed=42)
print(result.metadata.transformations[0].params)

# Composable multi-category pipeline
pipeline = DegradationPipeline(
    [
        ("uneven_illumination", 2),
        ("defocus_blur", 2),
        ("sensor_noise", 3),
        ("jpeg_compression", 3),
    ],
    seed=42,
)
degraded = pipeline.apply(image, image_id="sample_001")
```
