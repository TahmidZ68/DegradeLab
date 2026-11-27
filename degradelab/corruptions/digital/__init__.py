"""Digital degradation implementations."""

from degradelab.corruptions.digital.bit_depth import BitDepthReduction
from degradelab.corruptions.digital.color_quantization import ColorQuantization
from degradelab.corruptions.digital.jpeg import JpegCompression
from degradelab.corruptions.digital.pixelation import Pixelation
from degradelab.corruptions.digital.posterization import Posterization

__all__ = [
    "BitDepthReduction",
    "ColorQuantization",
    "JpegCompression",
    "Pixelation",
    "Posterization",
]
