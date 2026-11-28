from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint16]
TILE_SIZE = 128
STATISTICS = ("mean", "sd", "p10", "p50", "p90")
PERCENTILES = (10, 50, 90)


def check_image(image: Image, *, tiled: bool = False) -> None:
    if image.ndim != 2 or image.dtype != np.uint16 or not image.size:
        raise ValueError("Expected a nonempty two-dimensional uint16 image")
    if tiled and min(image.shape) < TILE_SIZE:
        raise ValueError("Expected at least one full 128 × 128 tile per channel")


def check_channels(images: Mapping[str, Image]) -> None:
    if not images:
        raise ValueError("Expected at least one named channel")
    shape = next(iter(images.values())).shape
    for name, image in images.items():
        if not name or "_given_" in name:
            raise ValueError(
                "Channel names must be nonempty and cannot contain '_given_'"
            )
        check_image(image, tiled=True)
        if image.shape != shape:
            raise ValueError("All channels must have the same shape")


def describe(values: NDArray[np.float64]) -> dict[str, float]:
    summary = values.mean(), values.std(), *np.percentile(values, PERCENTILES)
    return dict(zip(STATISTICS, map(float, summary), strict=True))
