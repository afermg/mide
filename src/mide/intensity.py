from collections.abc import Mapping
from types import ModuleType
from typing import Literal

import numpy as np

from ._images import STATISTICS, TILE_SIZE, Image, check_channels, check_image, describe

IntensityBackend = Literal["numpy", "numba"]
MeanIntensityBackend = Literal[IntensityBackend, "gpu"]


def _numba_kernels() -> ModuleType:
    try:
        from . import _kernels
    except ModuleNotFoundError as error:
        if error.name != "numba":
            raise
        raise ImportError("Install mide[numba] to use the Numba backend") from error
    return _kernels


def _gpu_backend() -> ModuleType:
    try:
        from . import _gpu
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise ImportError("Install mide[gpu] to use the GPU backend") from error
    return _gpu


def mean_intensity(image: Image, *, backend: MeanIntensityBackend = "numpy") -> float:
    """Return the mean of the unshifted pixels, with float32 output."""
    check_image(image)
    if backend == "numpy":
        return float(image.mean(dtype=np.float32))
    if backend == "numba":
        return float(_numba_kernels().mean_intensity(image[None, :, :])[0])
    if backend == "gpu":
        return float(_gpu_backend().mean_intensity(image))
    raise ValueError(f"Unknown intensity backend: {backend}")


def intensity_profile(
    images: Mapping[str, Image], *, backend: IntensityBackend = "numpy"
) -> dict[str, float]:
    """Summarize raw pixels and 128-pixel tile means for each named channel."""
    check_channels(images)
    if backend not in ("numpy", "numba"):
        raise ValueError(f"Unknown intensity backend: {backend}")
    kernels = _numba_kernels() if backend == "numba" else None
    pixels, tiles = {}, {}
    for channel, image in images.items():
        if kernels is not None:
            stats = kernels.pixel_stats(image)
            pixels[channel] = dict(zip(STATISTICS, map(float, stats), strict=True))
        else:
            pixels[channel] = describe(image.astype(np.float64))

        height, width = (dim // TILE_SIZE for dim in image.shape)
        cropped = image[: height * TILE_SIZE, : width * TILE_SIZE]
        tile_means = cropped.reshape(height, TILE_SIZE, width, TILE_SIZE).mean(
            axis=(1, 3)
        )
        tiles[channel] = describe(tile_means)

    return {
        f"{family}_{statistic}_{channel}": stats[statistic]
        for family, summaries in (("pixel", pixels), ("tileint", tiles))
        for channel, stats in summaries.items()
        for statistic in STATISTICS
    }
