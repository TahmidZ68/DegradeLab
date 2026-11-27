"""Spatial transformation corruption implementations."""

from degradelab.corruptions.spatial.affine import AffineTransform
from degradelab.corruptions.spatial.elastic import ElasticTransform
from degradelab.corruptions.spatial.occlusion import RandomOcclusion
from degradelab.corruptions.spatial.perspective import PerspectiveTransform

__all__ = [
    "AffineTransform",
    "ElasticTransform",
    "PerspectiveTransform",
    "RandomOcclusion",
]
