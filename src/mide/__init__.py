"""Segmentation-free descriptors for images."""

from .compression import bits_per_pixel, compression_profile
from .intensity import intensity_profile, mean_intensity

__all__ = [
    "bits_per_pixel",
    "compression_profile",
    "intensity_profile",
    "mean_intensity",
]
