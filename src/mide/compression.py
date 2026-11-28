from collections.abc import Mapping
from itertools import permutations
from typing import Literal

import imagecodecs
import numpy as np
from numpy.typing import NDArray

from ._images import (
    PERCENTILES,
    STATISTICS,
    TILE_SIZE,
    Image,
    check_channels,
    check_image,
    describe,
)
from .intensity import _gpu_backend, _numba_kernels

CompressionBackend = Literal["jpegxl", "numba", "gpu"]
SCALES = (1, 2, 4, 8)


def _jpegxl(image: Image) -> float:
    encoded = imagecodecs.jpegxl_encode(
        np.ascontiguousarray(image), lossless=True, effort=1, numthreads=1
    )
    return 8 * len(encoded) / image.size


def bits_per_pixel(
    image: Image, *, backend: CompressionBackend = "jpegxl", shift: int = 4
) -> float:
    """Measure JPEG-XL bits per pixel or estimate them with Numba or CUDA."""
    check_image(image)
    if not isinstance(shift, int) or not 0 <= shift <= 15:
        raise ValueError("shift must be an integer from 0 to 15")
    if backend == "jpegxl":
        return _jpegxl(image >> np.uint16(shift))
    if backend == "numba":
        return float(_numba_kernels().bpp(image, shift))
    if backend == "gpu":
        return float(_gpu_backend().bits_per_pixel(image, shift))
    raise ValueError(f"Unknown compression backend: {backend}")


def _block_sum(image: NDArray[np.uint32]) -> NDArray[np.uint32]:
    height, width = (dimension // 2 * 2 for dimension in image.shape)
    cropped = image[:height, :width]
    return (
        cropped[::2, ::2]
        + cropped[1::2, ::2]
        + cropped[::2, 1::2]
        + cropped[1::2, 1::2]
    )


def _jpegxl_profile(
    images: Mapping[str, Image], include_mean: bool
) -> dict[str, float]:
    scales: dict[tuple[int, str], float] = {}
    tiles: dict[str, dict[str, float]] = {}
    centered = {}
    variances = {}
    for channel, image in images.items():
        quantized = image >> np.uint16(4)
        scales[1, channel] = _jpegxl(quantized)
        sums = image.astype(np.uint32)
        for depth, scale in enumerate(SCALES[1:], start=1):
            sums = _block_sum(sums)
            reduced = (sums >> (4 + 2 * depth)).astype(np.uint16)
            scales[scale, channel] = _jpegxl(reduced)
            if scale == 2:
                reduced_float = reduced.astype(np.float32)
                centered[channel] = reduced_float - reduced_float.mean()
                variances[channel] = float(
                    (centered[channel] * centered[channel]).mean()
                )
        height, width = (dim // TILE_SIZE * TILE_SIZE for dim in image.shape)
        tiles[channel] = describe(
            np.array(
                [
                    _jpegxl(quantized[top : top + TILE_SIZE, left : left + TILE_SIZE])
                    for top in range(0, height, TILE_SIZE)
                    for left in range(0, width, TILE_SIZE)
                ]
            )
        )

    result = {
        f"bpp_s{scale}_{channel}": scales[scale, channel]
        for scale in SCALES
        for channel in images
    }
    for channel, predictor in permutations(images, 2):
        target, source = centered[channel], centered[predictor]
        variance = variances[predictor]
        slope = float((target * source).mean()) / variance if variance > 0 else 0.0
        residual = np.rint(target - np.float32(slope) * source)
        unsigned = (residual - residual.min()).clip(0, 65535).astype(np.uint16)
        result[f"cond_{channel}_given_{predictor}"] = _jpegxl(unsigned)

    result.update(
        (f"tile_{statistic}_{channel}", features[statistic])
        for statistic in STATISTICS
        for channel, features in tiles.items()
    )
    if include_mean:
        result.update(
            (f"meanint_{channel}", float(image.mean(dtype=np.float32)))
            for channel, image in images.items()
        )
    return result


def _numba_profile(
    images: Mapping[str, Image], include_mean: bool, parallel: bool
) -> dict[str, float]:
    kernels = _numba_kernels()
    stack = kernels.bpp_stack_par if parallel else kernels.bpp_stack
    tile_kernel = kernels.bpp_tiles_par if parallel else kernels.bpp_tiles
    residual_kernel = kernels.cond_residuals_par if parallel else kernels.cond_residuals
    channels = tuple(images)
    raw = np.ascontiguousarray(np.stack(list(images.values())))
    values = {1: stack(raw, 4)}
    sums = kernels.half_sum(raw)
    halves = (sums >> 6).astype(np.uint16)
    values[2] = stack(halves, 0)
    for depth, scale in enumerate(SCALES[2:], start=2):
        sums = kernels.half_sum(sums)
        values[scale] = stack(sums, 4 + 2 * depth)

    result = {
        f"bpp_s{scale}_{channel}": float(values[scale][index])
        for scale in SCALES
        for index, channel in enumerate(channels)
    }
    pairs = list(permutations(range(len(channels)), 2))
    if pairs:
        targets, predictors = np.array(pairs, dtype=np.int64).T
        residuals = stack(residual_kernel(halves, targets, predictors), 0)
        result.update(
            (f"cond_{channels[target]}_given_{channels[predictor]}", float(value))
            for (target, predictor), value in zip(pairs, residuals, strict=True)
        )

    tiles = tile_kernel(raw, TILE_SIZE, 4)
    summaries = tiles.mean(1), tiles.std(1), *np.percentile(tiles, PERCENTILES, axis=1)
    result.update(
        (f"tile_{statistic}_{channel}", float(values_by_channel[index]))
        for statistic, values_by_channel in zip(STATISTICS, summaries, strict=True)
        for index, channel in enumerate(channels)
    )
    if include_mean:
        result.update(
            (f"meanint_{channel}", float(mean))
            for channel, mean in zip(channels, kernels.mean_intensity(raw), strict=True)
        )
    return result


def compression_profile(
    images: Mapping[str, Image],
    *,
    backend: CompressionBackend = "jpegxl",
    include_mean: bool = False,
    parallel: bool = False,
) -> dict[str, float]:
    """Return draft-compatible multiscale, residual and tile bpp features."""
    check_channels(images)
    if backend == "numba":
        return _numba_profile(images, include_mean, parallel)
    if backend in ("jpegxl", "gpu") and parallel:
        raise ValueError("parallel is only supported by the numba backend")
    if backend == "jpegxl":
        return _jpegxl_profile(images, include_mean)
    if backend == "gpu":
        return dict(_gpu_backend().compression_profile(images, SCALES, include_mean))
    raise ValueError(f"Unknown compression backend: {backend}")
