"""Benchmark compatibility audit matrix across all 34 DegradeLab corruptions.

Distinguishes the 15 primary ImageNet-C evaluation corruptions from the 4 extra
validation corruptions (``speckle_noise``, ``gaussian_blur``, ``spatter``,
``saturate``) defined in Hendrycks & Dietterich (ICLR 2019).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

CompatibilityStatus = Literal[
    "Exact reference-compatible implementation",
    "Algorithmically similar but parameter-incompatible",
    "Conceptually related but implementation differs",
    "No direct benchmark equivalent",
]

_IMAGENET_C_SRC = (
    "Hendrycks & Dietterich (ICLR 2019), hendrycks/robustness "
    "ImageNet-C/imagenet_c/imagenet_c/corruptions.py"
)
_CIFAR_C_SRC = (
    "Hendrycks & Dietterich (ICLR 2019), hendrycks/robustness "
    "ImageNet-C/create_c/make_cifar_c.py"
)


class CompatibilityEntry(BaseModel):
    """Compatibility record comparing a DegradeLab corruption against benchmark references."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    degradelab_corruption: str
    reference_benchmark_corruption: str
    algorithm_similarity: str
    parameter_schedule_similarity: str
    implementation_differences: str
    compatibility_status: CompatibilityStatus
    evidence_and_references: str
    reference_registry_name: str | None = None


COMPATIBILITY_MATRIX: tuple[CompatibilityEntry, ...] = (
    # --- Noise (6) ---
    CompatibilityEntry(
        degradelab_corruption="gaussian_noise",
        reference_benchmark_corruption="ImageNet-C & CIFAR-10-C: gaussian_noise",
        algorithm_similarity="Identical additive N(0, std^2) clipped to [0, 1].",
        parameter_schedule_similarity=(
            "DegradeLab [0.02..0.24] differs from ImageNet-C [0.08..0.38] and CIFAR-C [0.04..0.10]."
        ),
        implementation_differences=(
            "Native schedule uses isolated PCG64 RNG and milder sigma range; exact reference "
            "schedules are available in imagenet_c_registry and cifar_c_registry."
        ),
        compatibility_status="Algorithmically similar but parameter-incompatible",
        evidence_and_references=f"{_IMAGENET_C_SRC}; {_CIFAR_C_SRC}",
        reference_registry_name="imagenet_c_registry['gaussian_noise']",
    ),
    CompatibilityEntry(
        degradelab_corruption="poisson_noise",
        reference_benchmark_corruption="ImageNet-C: shot_noise",
        algorithm_similarity="Identical Poisson(x * c) / c scaling clipped to [0, 1].",
        parameter_schedule_similarity=(
            "DegradeLab peak_photons [250..8] differs from ImageNet-C [60, 25, 12, 5, 3]."
        ),
        implementation_differences=(
            "Parameter range differs; exact ImageNet-C shot_noise schedule is provided separately."
        ),
        compatibility_status="Algorithmically similar but parameter-incompatible",
        evidence_and_references=_IMAGENET_C_SRC,
        reference_registry_name="imagenet_c_registry['shot_noise']",
    ),
    CompatibilityEntry(
        degradelab_corruption="speckle_noise",
        reference_benchmark_corruption=(
            "ImageNet-C Validation (Extra): speckle_noise (not primary 15)"
        ),
        algorithm_similarity="Identical multiplicative x + x * N(0, std^2) clipped to [0, 1].",
        parameter_schedule_similarity=(
            "DegradeLab [0.06..0.42] differs from ImageNet-C [0.15, 0.20, 0.35, 0.45, 0.60]."
        ),
        implementation_differences=(
            "ImageNet-C speckle_noise belongs to the 4 extra validation corruptions, not the "
            "15 primary evaluation corruptions; exact schedule is in imagenet_c_registry."
        ),
        compatibility_status="Algorithmically similar but parameter-incompatible",
        evidence_and_references=_IMAGENET_C_SRC,
        reference_registry_name="imagenet_c_registry['speckle_noise']",
    ),
    CompatibilityEntry(
        degradelab_corruption="salt_and_pepper_noise",
        reference_benchmark_corruption="ImageNet-C: impulse_noise (via skimage mode='s&p')",
        algorithm_similarity=(
            "Same bipolar {0, 1} impulse mechanism when per_channel=True."
        ),
        parameter_schedule_similarity=(
            "DegradeLab [0.005..0.120] and per_channel=False differ from ImageNet-C "
            "[0.03, 0.06, 0.09, 0.17, 0.27] per-channel."
        ),
        implementation_differences=(
            "ImageNet-C impulse_noise uses skimage.util.random_noise(mode='s&p') per-channel; "
            "DegradeLab defaults to spatial pixel-wise spikes."
        ),
        compatibility_status="Algorithmically similar but parameter-incompatible",
        evidence_and_references=_IMAGENET_C_SRC,
        reference_registry_name="imagenet_c_registry['impulse_noise']",
    ),
    CompatibilityEntry(
        degradelab_corruption="impulse_noise",
        reference_benchmark_corruption="ImageNet-C: impulse_noise (conceptual name only)",
        algorithm_similarity="Differs: random-valued Uniform[0, 1] spikes vs bipolar {0, 1}.",
        parameter_schedule_similarity="DegradeLab [0.01..0.20] vs ImageNet-C [0.03..0.27].",
        implementation_differences=(
            "DegradeLab implements random-valued impulse spikes rather than binary salt-and-pepper."
        ),
        compatibility_status="Conceptually related but implementation differs",
        evidence_and_references=_IMAGENET_C_SRC,
    ),
    CompatibilityEntry(
        degradelab_corruption="sensor_noise",
        reference_benchmark_corruption="None (composite shot + read + column FPN)",
        algorithm_similarity="No direct 15-corruption benchmark counterpart.",
        parameter_schedule_similarity="DegradeLab-native composite schedule.",
        implementation_differences="Models shot, read, and column fixed-pattern noise jointly.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="Foi et al. (2008) Poisson-Gaussian sensor noise concept.",
    ),
    # --- Blur (5) ---
    CompatibilityEntry(
        degradelab_corruption="gaussian_blur",
        reference_benchmark_corruption=(
            "ImageNet-C Validation (Extra): gaussian_blur (not primary 15)"
        ),
        algorithm_similarity="Both apply isotropic 2D Gaussian smoothing.",
        parameter_schedule_similarity="DegradeLab [0.8..6.0] vs ImageNet-C [1, 2, 3, 4, 6].",
        implementation_differences=(
            "ImageNet-C gaussian_blur is an extra validation corruption; DegradeLab uses OpenCV "
            "BORDER_REFLECT_101 vs skimage.filters.gaussian (nearest, truncate=4)."
        ),
        compatibility_status="Conceptually related but implementation differs",
        evidence_and_references=_IMAGENET_C_SRC,
    ),
    CompatibilityEntry(
        degradelab_corruption="defocus_blur",
        reference_benchmark_corruption="ImageNet-C: defocus_blur",
        algorithm_similarity=(
            "Both convolve with a Gaussian-smoothed circular disk PSF via cv2.filter2D."
        ),
        parameter_schedule_similarity=(
            "DegradeLab radius [1.5..8.5] differs from ImageNet-C [(3,0.1), (4,0.5), (6,0.5), "
            "(8,0.5), (10,0.5)]."
        ),
        implementation_differences=(
            "Kernel support sizing and alias_sigma differ; exact ImageNet-C disk implementation "
            "is provided in imagenet_c_registry."
        ),
        compatibility_status="Conceptually related but implementation differs",
        evidence_and_references=_IMAGENET_C_SRC,
        reference_registry_name="imagenet_c_registry['defocus_blur']",
    ),
    CompatibilityEntry(
        degradelab_corruption="motion_blur",
        reference_benchmark_corruption="ImageNet-C & CIFAR-10-C: motion_blur",
        algorithm_similarity="Both apply directional linear motion blur.",
        parameter_schedule_similarity=(
            "DegradeLab kernel_size [5..35] vs ImageNet-C (radius, sigma)."
        ),
        implementation_differences=(
            "ImageNet-C relies on ImageMagick/wand MagickMotionBlurImage; DegradeLab uses a "
            "pure-OpenCV rotated linear PSF kernel."
        ),
        compatibility_status="Conceptually related but implementation differs",
        evidence_and_references=f"{_IMAGENET_C_SRC}; {_CIFAR_C_SRC}",
    ),
    CompatibilityEntry(
        degradelab_corruption="zoom_blur",
        reference_benchmark_corruption="ImageNet-C: zoom_blur",
        algorithm_similarity="Both average center-cropped magnified frames.",
        parameter_schedule_similarity=(
            "DegradeLab linear max_zoom [1.08..1.46] vs ImageNet-C np.arange schedules."
        ),
        implementation_differences=(
            "DegradeLab uses cv2.resize; ImageNet-C uses scipy.ndimage.zoom(order=1). "
            "Exact ImageNet-C zoom_blur is provided in imagenet_c_registry."
        ),
        compatibility_status="Conceptually related but implementation differs",
        evidence_and_references=_IMAGENET_C_SRC,
        reference_registry_name="imagenet_c_registry['zoom_blur']",
    ),
    CompatibilityEntry(
        degradelab_corruption="median_blur",
        reference_benchmark_corruption="None",
        algorithm_similarity="No direct ImageNet-C or CIFAR-C counterpart.",
        parameter_schedule_similarity="DegradeLab-native odd kernel sizes [3, 5, 7, 9, 13].",
        implementation_differences="Non-linear spatial median filter via scipy.ndimage.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="Standard non-linear edge-preserving smoothing.",
    ),
    # --- Lighting (8) ---
    CompatibilityEntry(
        degradelab_corruption="brightness",
        reference_benchmark_corruption="ImageNet-C: brightness",
        algorithm_similarity="Both shift image brightness additively.",
        parameter_schedule_similarity="DegradeLab delta [0.08..0.44] vs ImageNet-C [0.1..0.5].",
        implementation_differences=(
            "DegradeLab shifts RGB intensities directly; ImageNet-C converts RGB->HSV, adds c to "
            "the Value channel, and converts back. Exact HSV brightness is in imagenet_c_registry."
        ),
        compatibility_status="Conceptually related but implementation differs",
        evidence_and_references=_IMAGENET_C_SRC,
        reference_registry_name="imagenet_c_registry['brightness']",
    ),
    CompatibilityEntry(
        degradelab_corruption="contrast",
        reference_benchmark_corruption="ImageNet-C: contrast",
        algorithm_similarity="Identical mean-centered scaling (x - mean) * c + mean.",
        parameter_schedule_similarity=(
            "DegradeLab [0.80, 0.65, 0.50, 0.35, 0.20] differs from ImageNet-C "
            "[0.4, 0.3, 0.2, 0.1, 0.05]."
        ),
        implementation_differences=(
            "Only the factor schedule differs when pivot_mode='mean'; exact ImageNet-C "
            "contrast is provided in imagenet_c_registry."
        ),
        compatibility_status="Algorithmically similar but parameter-incompatible",
        evidence_and_references=_IMAGENET_C_SRC,
        reference_registry_name="imagenet_c_registry['contrast']",
    ),
    CompatibilityEntry(
        degradelab_corruption="low_light",
        reference_benchmark_corruption="None (closest related: darkening / low-exposure)",
        algorithm_similarity="No direct ImageNet-C 15-corruption counterpart.",
        parameter_schedule_similarity="DegradeLab-native (exposure_factor, gamma) schedule.",
        implementation_differences="Power compression + linear exposure scaling.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="DegradeLab-native photometric underexposure model.",
    ),
    CompatibilityEntry(
        degradelab_corruption="gamma_distortion",
        reference_benchmark_corruption="None",
        algorithm_similarity="No direct ImageNet-C or CIFAR-C counterpart.",
        parameter_schedule_similarity="DegradeLab-native gamma [1.25..2.90].",
        implementation_differences="Power-law tone distortion.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="DegradeLab-native non-linear tone curve.",
    ),
    CompatibilityEntry(
        degradelab_corruption="overexposure",
        reference_benchmark_corruption="None",
        algorithm_similarity="No direct ImageNet-C or CIFAR-C counterpart.",
        parameter_schedule_similarity="DegradeLab-native gain + bloom schedule.",
        implementation_differences="Gain saturation plus Gaussian excess bloom.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="DegradeLab-native highlight saturation approximation.",
    ),
    CompatibilityEntry(
        degradelab_corruption="uneven_illumination",
        reference_benchmark_corruption="None",
        algorithm_similarity="No direct ImageNet-C or CIFAR-C counterpart.",
        parameter_schedule_similarity="DegradeLab-native gradient/radial attenuation.",
        implementation_differences="Synthetic 2D spatial shading.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="DegradeLab-native illumination gradient approximation.",
    ),
    CompatibilityEntry(
        degradelab_corruption="shadow_simulation",
        reference_benchmark_corruption="None",
        algorithm_similarity="No direct ImageNet-C or CIFAR-C counterpart.",
        parameter_schedule_similarity="DegradeLab-native opacity/coverage schedule.",
        implementation_differences="Soft-edged 2D half-plane shadow mask.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="DegradeLab-native cast shadow approximation.",
    ),
    CompatibilityEntry(
        degradelab_corruption="lens_flare",
        reference_benchmark_corruption="None",
        algorithm_similarity="No direct ImageNet-C or CIFAR-C counterpart.",
        parameter_schedule_similarity="DegradeLab-native intensity/ghost schedule.",
        implementation_differences="Procedural starburst + ghost disc overlay.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="DegradeLab-native synthetic lens flare.",
    ),
    # --- Weather (5) ---
    CompatibilityEntry(
        degradelab_corruption="fog",
        reference_benchmark_corruption="ImageNet-C & CIFAR-10-C: fog",
        algorithm_similarity="Both blend synthetic spatial mist/veiling glare over the image.",
        parameter_schedule_similarity=(
            "DegradeLab density [0.18..0.82] vs ImageNet-C plasma parameters."
        ),
        implementation_differences=(
            "ImageNet-C uses diamond-square plasma_fractal additive/normalized haze; DegradeLab "
            "uses multi-scale cubic mist fields and transmission airlight blending."
        ),
        compatibility_status="Conceptually related but implementation differs",
        evidence_and_references=f"{_IMAGENET_C_SRC}; {_CIFAR_C_SRC}",
    ),
    CompatibilityEntry(
        degradelab_corruption="snow",
        reference_benchmark_corruption="ImageNet-C & CIFAR-10-C: snow",
        algorithm_similarity="Both synthesize falling snowflakes and bright atmospheric veiling.",
        parameter_schedule_similarity="DegradeLab density/veil vs ImageNet-C 7-tuple schedule.",
        implementation_differences=(
            "ImageNet-C relies on snow_layer thresholding + ImageMagick motion blur; DegradeLab "
            "uses deterministic RNG droplets + OpenCV motion PSF."
        ),
        compatibility_status="Conceptually related but implementation differs",
        evidence_and_references=f"{_IMAGENET_C_SRC}; {_CIFAR_C_SRC}",
    ),
    CompatibilityEntry(
        degradelab_corruption="frost",
        reference_benchmark_corruption="ImageNet-C & CIFAR-10-C: frost",
        algorithm_similarity="Both overlay crystalline frost attenuation onto the image.",
        parameter_schedule_similarity="DegradeLab opacity/blur vs ImageNet-C asset blend weights.",
        implementation_differences=(
            "ImageNet-C composites pre-cropped frost photographs (frost1..6.png); DegradeLab "
            "generates procedural multi-scale crystalline fields."
        ),
        compatibility_status="Conceptually related but implementation differs",
        evidence_and_references=f"{_IMAGENET_C_SRC}; {_CIFAR_C_SRC}",
    ),
    CompatibilityEntry(
        degradelab_corruption="haze",
        reference_benchmark_corruption="None (closest related: ImageNet-C fog)",
        algorithm_similarity="No direct ImageNet-C 15-corruption counterpart.",
        parameter_schedule_similarity="DegradeLab-native vertical scattering gradient.",
        implementation_differences="Koschmieder-inspired vertical depth gradient.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="Koschmieder atmospheric scattering model.",
    ),
    CompatibilityEntry(
        degradelab_corruption="rain",
        reference_benchmark_corruption=(
            "None (ImageNet-C uses spatter/snow rather than rain streaks)"
        ),
        algorithm_similarity="No direct ImageNet-C 15-corruption counterpart.",
        parameter_schedule_similarity="DegradeLab-native drop_density/streak_length.",
        implementation_differences="Procedural slanted droplet streaks + veiling haze.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="DegradeLab-native screen-space rain approximation.",
    ),
    # --- Digital (5) ---
    CompatibilityEntry(
        degradelab_corruption="jpeg_compression",
        reference_benchmark_corruption="ImageNet-C & CIFAR-10-C: jpeg_compression",
        algorithm_similarity="Identical PIL in-memory JPEG encode/decode roundtrip.",
        parameter_schedule_similarity=(
            "DegradeLab quality [75, 55, 35, 20, 10] differs from ImageNet-C [25, 18, 15, 10, 7]."
        ),
        implementation_differences=(
            "Quality schedule differs; exact ImageNet-C schedule is in imagenet_c_registry."
        ),
        compatibility_status="Algorithmically similar but parameter-incompatible",
        evidence_and_references=_IMAGENET_C_SRC,
        reference_registry_name="imagenet_c_registry['jpeg_compression']",
    ),
    CompatibilityEntry(
        degradelab_corruption="pixelation",
        reference_benchmark_corruption="ImageNet-C & CIFAR-10-C: pixelate",
        algorithm_similarity="Both downsample then reconstruct sharp rectangular pixel blocks.",
        parameter_schedule_similarity=(
            "DegradeLab integer block_size [2, 4, 6, 8, 12] vs ImageNet-C [0.6..0.25] & "
            "CIFAR-C [0.95..0.65]."
        ),
        implementation_differences=(
            "DegradeLab uses cv2.INTER_AREA + cv2.INTER_NEAREST; ImageNet-C/CIFAR-C use "
            "PIL.Image.Resampling.BOX. Exact reference variants are in benchmark registries."
        ),
        compatibility_status="Conceptually related but implementation differs",
        evidence_and_references=f"{_IMAGENET_C_SRC}; {_CIFAR_C_SRC}",
        reference_registry_name="imagenet_c_registry['pixelate']",
    ),
    CompatibilityEntry(
        degradelab_corruption="color_quantization",
        reference_benchmark_corruption="None",
        algorithm_similarity="No direct ImageNet-C or CIFAR-C counterpart.",
        parameter_schedule_similarity="DegradeLab-native palette sizes [64..4].",
        implementation_differences="PIL median-cut palette quantization.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="DegradeLab-native digital palette reduction.",
    ),
    CompatibilityEntry(
        degradelab_corruption="posterization",
        reference_benchmark_corruption="None",
        algorithm_similarity="No direct ImageNet-C or CIFAR-C counterpart.",
        parameter_schedule_similarity="DegradeLab-native levels [24..2].",
        implementation_differences="Uniform per-channel tone quantization.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="DegradeLab-native digital posterization.",
    ),
    CompatibilityEntry(
        degradelab_corruption="bit_depth_reduction",
        reference_benchmark_corruption="None",
        algorithm_similarity="No direct ImageNet-C or CIFAR-C counterpart.",
        parameter_schedule_similarity="DegradeLab-native bit depths [6..2].",
        implementation_differences="Uniform ADC bit-depth truncation with optional TPDF dither.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="DegradeLab-native bit-depth quantization.",
    ),
    # --- Spatial (4) ---
    CompatibilityEntry(
        degradelab_corruption="elastic_transform",
        reference_benchmark_corruption="ImageNet-C & CIFAR-10-C: elastic_transform",
        algorithm_similarity=(
            "Both warp pixels via Gaussian-smoothed 2D random displacement fields."
        ),
        parameter_schedule_similarity=(
            "DegradeLab uses resolution-relative (alpha_frac, sigma_frac) vs ImageNet-C's "
            "fixed 244-pixel constants (known typo for 224) and CIFAR-C's 32-pixel constants."
        ),
        implementation_differences=(
            "DegradeLab uses cv2.remap (jointly warping RGBA alpha); ImageNet-C uses "
            "scipy.ndimage.map_coordinates and skimage gaussian(truncate=3)."
        ),
        compatibility_status="Conceptually related but implementation differs",
        evidence_and_references=f"{_IMAGENET_C_SRC}; {_CIFAR_C_SRC}; Simard et al. (2003)",
    ),
    CompatibilityEntry(
        degradelab_corruption="affine_transform",
        reference_benchmark_corruption="None",
        algorithm_similarity="No direct ImageNet-C 15-corruption counterpart.",
        parameter_schedule_similarity="DegradeLab-native bounded rotation/shift/scale/shear.",
        implementation_differences="OpenCV warpAffine with joint RGBA alpha warping.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="DegradeLab-native spatial affine perturbation.",
    ),
    CompatibilityEntry(
        degradelab_corruption="perspective_transform",
        reference_benchmark_corruption="None",
        algorithm_similarity="No direct ImageNet-C 15-corruption counterpart.",
        parameter_schedule_similarity="DegradeLab-native corner distortion_scale [0.05..0.30].",
        implementation_differences="OpenCV homography warp with joint RGBA alpha warping.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="DegradeLab-native projective perturbation.",
    ),
    CompatibilityEntry(
        degradelab_corruption="random_occlusion",
        reference_benchmark_corruption="None (conceptual link to Cutout / Random Erasing)",
        algorithm_similarity="No direct ImageNet-C 15-corruption counterpart.",
        parameter_schedule_similarity="DegradeLab-native patch count & area_fraction.",
        implementation_differences="Deterministic rectangular patch masking.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="DeVries & Taylor (2017); Zhong et al. (2020).",
    ),
    # --- Resolution (1) ---
    CompatibilityEntry(
        degradelab_corruption="resolution_downscale",
        reference_benchmark_corruption="None (distinct from ImageNet-C BOX pixelate)",
        algorithm_similarity="No direct ImageNet-C 15-corruption counterpart.",
        parameter_schedule_similarity="DegradeLab-native scale_factor [0.75..0.15].",
        implementation_differences="Area downsampling + bilinear reconstruction.",
        compatibility_status="No direct benchmark equivalent",
        evidence_and_references="DegradeLab-native resolution reduction model.",
    ),
)


def get_compatibility_matrix() -> list[CompatibilityEntry]:
    """Return the audited compatibility matrix across all 34 DegradeLab corruptions."""
    return list(COMPATIBILITY_MATRIX)
