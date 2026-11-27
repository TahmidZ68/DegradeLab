"""Noise corruption implementations."""

from degradelab.corruptions.noise.gaussian import GaussianNoise
from degradelab.corruptions.noise.impulse import ImpulseNoise
from degradelab.corruptions.noise.poisson import PoissonNoise
from degradelab.corruptions.noise.salt_and_pepper import SaltAndPepperNoise
from degradelab.corruptions.noise.sensor import SensorNoise
from degradelab.corruptions.noise.speckle import SpeckleNoise

__all__ = [
    "GaussianNoise",
    "ImpulseNoise",
    "PoissonNoise",
    "SaltAndPepperNoise",
    "SensorNoise",
    "SpeckleNoise",
]
