"""The archived MED/HybridUint compression profile and raw mean on CUDA."""

from collections.abc import Mapping
from itertools import permutations

import numpy as np
import torch

from ._images import PERCENTILES, STATISTICS, TILE_SIZE, Image

TOKEN_COUNT = 42


def _as_cuda(raw: Image) -> torch.Tensor:
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError(
            "The GPU backend requires a CUDA-enabled PyTorch build and a visible NVIDIA GPU"
        )
    contiguous = np.require(raw, requirements=["C", "W"])
    return torch.from_numpy(contiguous.view(np.int16)).to("cuda").int() & 0xFFFF


def _med_residual(images: torch.Tensor) -> torch.Tensor:
    """MED with JPEG-XL modular edges: above on column 0, left on row 0."""
    west = torch.zeros_like(images)
    west[:, :, 1:] = images[:, :, :-1]
    west[:, 1:, 0] = images[:, :-1, 0]
    north = torch.zeros_like(images)
    north[:, 1:, :] = images[:, :-1, :]
    north[:, 0, :] = west[:, 0, :]
    northwest = west.clone()
    northwest[:, 1:, 1:] = images[:, :-1, :-1]
    low, high = torch.minimum(west, north), torch.maximum(west, north)
    prediction = torch.minimum(torch.maximum(west + north - northwest, low), high)
    return images - prediction


def _hybrid_uint(errors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """HybridUint(4, 1, 0), with the benchmark's exact log2 correction."""
    zigzag = torch.where(errors >= 0, 2 * errors, -2 * errors - 1).long()
    small = zigzag < 16
    exponent = zigzag.clamp_min(1).double().log2().floor().long()
    one = torch.ones_like(exponent)
    exponent = (
        exponent
        + ((one << (exponent + 1)) <= zigzag).long()
        - ((one << exponent) > zigzag).long()
    )
    next_bit = (zigzag >> (exponent - 1).clamp_min(0)) & 1
    tokens = torch.where(small, zigzag, 16 + 2 * (exponent - 4) + next_bit)
    extra_bits = torch.where(small, 0, exponent - 1)
    return tokens, extra_bits


def _estimate(images: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
    """Batch independent dense histograms; 16-bit MED residuals use tokens 0–41."""
    results = []
    for batch in images.split(chunk_size):
        tokens, extra_bits = _hybrid_uint(_med_residual(batch).flatten(1))
        count, pixels = tokens.shape
        offsets = torch.arange(count, device=batch.device)[:, None] * TOKEN_COUNT
        counts = (
            torch.bincount((tokens + offsets).flatten(), minlength=count * TOKEN_COUNT)
            .reshape(count, TOKEN_COUNT)
            .double()
        )
        totals = counts.sum(dim=1)
        entropy_bits = totals * totals.log2() - (
            counts * counts.clamp_min(1).log2()
        ).sum(dim=1)
        results.append((entropy_bits + extra_bits.sum(dim=1)) / pixels)
    return torch.cat(results)


def _half_sum(images: torch.Tensor) -> torch.Tensor:
    height, width = (dim // 2 * 2 for dim in images.shape[-2:])
    cropped = images[:, :height, :width]
    return (
        cropped[:, ::2, ::2]
        + cropped[:, 1::2, ::2]
        + cropped[:, ::2, 1::2]
        + cropped[:, 1::2, 1::2]
    )


def _tiles(images: torch.Tensor) -> torch.Tensor:
    count, height, width = images.shape
    rows, columns = height // TILE_SIZE, width // TILE_SIZE
    return (
        images[:, : rows * TILE_SIZE, : columns * TILE_SIZE]
        .reshape(count, rows, TILE_SIZE, columns, TILE_SIZE)
        .permute(0, 1, 3, 2, 4)
        .reshape(-1, TILE_SIZE, TILE_SIZE)
    )


def _residuals(halves: torch.Tensor, pairs: list[tuple[int, int]]) -> torch.Tensor:
    floats = halves.float()
    centered = floats - floats.mean(dim=(1, 2), keepdim=True)
    variances = centered.square().mean(dim=(1, 2))
    residuals = []
    for target, source in pairs:
        covariance = (centered[target] * centered[source]).mean()
        variance = variances[source]
        beta = torch.where(variance > 0, covariance / variance.clamp_min(1e-30), 0)
        residual = (centered[target] - beta * centered[source]).round()
        residuals.append((residual - residual.amin()).clamp(0, 65535).int())
    return torch.stack(residuals)


def _means(raw: torch.Tensor) -> torch.Tensor:
    return raw.float().mean(dim=(-2, -1))


def bits_per_pixel(image: Image, shift: int) -> float:
    return float(_estimate(_as_cuda(image)[None, :, :] >> shift).item())


def mean_intensity(image: Image) -> float:
    return float(_means(_as_cuda(image)).item())


def compression_profile(
    images: Mapping[str, Image], scales: tuple[int, ...], include_mean: bool
) -> dict[str, float]:
    channels = tuple(images)
    raw = _as_cuda(np.stack(list(images.values())))
    quantized = raw >> 4
    sums = _half_sum(raw)
    halves = sums >> 6
    multiscale = {1: _estimate(quantized), 2: _estimate(halves)}
    for depth, scale in enumerate(scales[2:], start=2):
        sums = _half_sum(sums)
        multiscale[scale] = _estimate(sums >> (4 + 2 * depth))
    features = {
        f"bpp_s{scale}_{channel}": multiscale[scale][index]
        for scale in scales
        for index, channel in enumerate(channels)
    }

    pairs = list(permutations(range(len(channels)), 2))
    if pairs:
        residual_bpp = _estimate(_residuals(halves, pairs))
        features.update(
            (f"cond_{channels[target]}_given_{channels[source]}", value)
            for (target, source), value in zip(pairs, residual_bpp, strict=True)
        )

    tile_bpp = _estimate(_tiles(quantized), chunk_size=1024).reshape(len(channels), -1)
    quantiles = tile_bpp.new_tensor([percentile / 100 for percentile in PERCENTILES])
    summaries = (
        tile_bpp.mean(dim=1),
        tile_bpp.std(dim=1, unbiased=False),
        *torch.quantile(tile_bpp, quantiles, dim=1),
    )
    features.update(
        (f"tile_{statistic}_{channel}", values[index])
        for statistic, values in zip(STATISTICS, summaries, strict=True)
        for index, channel in enumerate(channels)
    )
    if include_mean:
        features.update(
            (f"meanint_{channel}", mean)
            for channel, mean in zip(channels, _means(raw), strict=True)
        )
    return dict(
        zip(features, torch.stack(list(features.values())).tolist(), strict=True)
    )
