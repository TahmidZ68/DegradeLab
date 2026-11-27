"""Built-in corruption implementations organized by degradation category."""

from degradelab.corruptions.blur import (
    DefocusBlur,
    GaussianBlur,
    MedianBlur,
    MotionBlur,
    ZoomBlur,
)
from degradelab.corruptions.digital import (
    BitDepthReduction,
    ColorQuantization,
    JpegCompression,
    Pixelation,
    Posterization,
)
from degradelab.corruptions.lighting import (
    Brightness,
    Contrast,
    GammaDistortion,
    LensFlare,
    LowLight,
    Overexposure,
    ShadowSimulation,
    UnevenIllumination,
)
from degradelab.corruptions.noise import (
    GaussianNoise,
    ImpulseNoise,
    PoissonNoise,
    SaltAndPepperNoise,
    SensorNoise,
    SpeckleNoise,
)
from degradelab.corruptions.resolution import ResolutionDownscale
from degradelab.corruptions.spatial import (
    AffineTransform,
    ElasticTransform,
    PerspectiveTransform,
    RandomOcclusion,
)
from degradelab.corruptions.weather import Fog, Frost, Haze, Rain, Snow

__all__ = [
    "AffineTransform",
    "BitDepthReduction",
    "Brightness",
    "ColorQuantization",
    "Contrast",
    "DefocusBlur",
    "ElasticTransform",
    "Fog",
    "Frost",
    "GammaDistortion",
    "GaussianBlur",
    "GaussianNoise",
    "Haze",
    "ImpulseNoise",
    "JpegCompression",
    "LensFlare",
    "LowLight",
    "MedianBlur",
    "MotionBlur",
    "Overexposure",
    "PerspectiveTransform",
    "Pixelation",
    "PoissonNoise",
    "Posterization",
    "Rain",
    "RandomOcclusion",
    "ResolutionDownscale",
    "SaltAndPepperNoise",
    "SensorNoise",
    "ShadowSimulation",
    "Snow",
    "SpeckleNoise",
    "UnevenIllumination",
    "ZoomBlur",
]
