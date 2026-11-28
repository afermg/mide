"""Private Numba kernels from the compression and intensity benchmarks."""

import math

import numpy as np
from numba import njit, prange

TOKEN_COUNT = 64

ZIGZAG_HISTOGRAM_LIMIT = 4096


@njit(cache=True, nogil=True, inline="always")
def _token(zigzag):

    if zigzag < 16:
        return zigzag, 0
    length = 0
    value = zigzag
    while value > 1:
        value >>= 1
        length += 1
    return 16 + 2 * (length - 4) + ((zigzag >> (length - 1)) & 1), length - 1


@njit(cache=True, nogil=True)
def bpp_region(image, r0, c0, height, width, shift):

    hu = np.zeros(ZIGZAG_HISTOGRAM_LIMIT, np.int64)
    htok = np.zeros(TOKEN_COUNT + 8, np.int64)
    buf = np.empty(width, np.int64)
    extra = 0
    for row in range(height):
        cur = image[r0 + row, c0 : c0 + width]
        if row == 0:
            buf[0] = np.int64(cur[0]) >> shift
            for column in range(1, width):
                buf[column] = (np.int64(cur[column]) >> shift) - (
                    np.int64(cur[column - 1]) >> shift
                )
        else:
            prv = image[r0 + row - 1, c0 : c0 + width]
            buf[0] = (np.int64(cur[0]) >> shift) - (np.int64(prv[0]) >> shift)
            for column in range(1, width):
                west = np.int64(cur[column - 1]) >> shift
                north = np.int64(prv[column]) >> shift
                northwest = np.int64(prv[column - 1]) >> shift
                gradient = west + north - northwest
                lo = min(west, north)
                hi = max(west, north)
                buf[column] = (np.int64(cur[column]) >> shift) - min(
                    max(gradient, lo), hi
                )
        for column in range(width):
            error = buf[column]
            zigzag = (error << 1) ^ (error >> 63)
            if zigzag < ZIGZAG_HISTOGRAM_LIMIT:
                hu[zigzag] += 1
            else:
                tile_size, nb = _token(zigzag)
                htok[tile_size] += 1
                extra += nb
    for zigzag in range(ZIGZAG_HISTOGRAM_LIMIT):
        count = hu[zigzag]
        if count > 0:
            tile_size, nb = _token(zigzag)
            htok[tile_size] += count
            extra += count * nb
    pixels = height * width
    bits = pixels * math.log2(pixels)
    for index in range(htok.shape[0]):
        count = htok[index]
        if count > 0:
            bits -= count * math.log2(count)
    return (bits + extra) / pixels


@njit(cache=True, nogil=True)
def bpp(image, shift=0):
    return bpp_region(image, 0, 0, image.shape[0], image.shape[1], shift)


@njit(cache=True, nogil=True)
def bpp_stack(xs, shift=0):

    out = np.empty(xs.shape[0])
    for index in range(xs.shape[0]):
        out[index] = bpp_region(xs[index], 0, 0, xs.shape[1], xs.shape[2], shift)
    return out


@njit(cache=True, nogil=True, parallel=True)
def bpp_stack_par(xs, shift=0):
    out = np.empty(xs.shape[0])
    for index in prange(xs.shape[0]):
        out[index] = bpp_region(xs[index], 0, 0, xs.shape[1], xs.shape[2], shift)
    return out


@njit(cache=True, nogil=True)
def bpp_tiles(xs, tile_size, shift=0):

    nh, nw = xs.shape[1] // tile_size, xs.shape[2] // tile_size
    out = np.empty((xs.shape[0], nh * nw))
    for index in range(xs.shape[0]):
        for left in range(nh):
            for right in range(nw):
                out[index, left * nw + right] = bpp_region(
                    xs[index],
                    left * tile_size,
                    right * tile_size,
                    tile_size,
                    tile_size,
                    shift,
                )
    return out


@njit(cache=True, nogil=True, parallel=True)
def bpp_tiles_par(xs, tile_size, shift=0):
    nh, nw = xs.shape[1] // tile_size, xs.shape[2] // tile_size
    nt = nh * nw
    out = np.empty((xs.shape[0], nt))
    for offset in prange(xs.shape[0] * nt):
        index, kk = offset // nt, offset % nt
        out[index, kk] = bpp_region(
            xs[index],
            (kk // nw) * tile_size,
            (kk % nw) * tile_size,
            tile_size,
            tile_size,
            shift,
        )
    return out


@njit(cache=True, nogil=True)
def half_sum(left):

    channels, height, width = left.shape[0], left.shape[1] // 2, left.shape[2] // 2
    out = np.empty((channels, height, width), np.uint32)
    for index in range(channels):
        for row in range(height):
            for column in range(width):
                out[index, row, column] = (
                    np.uint32(left[index, 2 * row, 2 * column])
                    + np.uint32(left[index, 2 * row + 1, 2 * column])
                    + np.uint32(left[index, 2 * row, 2 * column + 1])
                    + np.uint32(left[index, 2 * row + 1, 2 * column + 1])
                )
    return out


@njit(cache=True, nogil=True)
def _cond_one(cen, left, right, beta, buf, out):

    height, width = cen.shape[1], cen.shape[2]
    rounding_offset = np.float32(12582912.0)
    mn = np.int32(2**30)
    for row in range(height):
        for column in range(width):
            residual = np.int32(
                (cen[left, row, column] - beta * cen[right, row, column])
                + rounding_offset
                - rounding_offset
            )
            buf[row, column] = residual
            mn = min(mn, residual)
    for row in range(height):
        for column in range(width):
            out[row, column] = np.uint16(min(buf[row, column] - mn, 65535))


@njit(cache=True, nogil=True)
def _dot8(image, other):

    length = image.shape[0]
    acc = np.zeros(8)
    offset = length - length % 8
    for row in range(0, offset, 8):
        for index in range(8):
            acc[index] += np.float64(image[row + index] * other[row + index])
    total = 0.0
    for row in range(offset, length):
        total += np.float64(image[row] * other[row])
    return total + acc.sum()


@njit(cache=True, nogil=True)
def _center(v2):

    channels, height, width = v2.shape
    length = height * width
    cen = np.empty((channels, length), np.float32)
    for count in range(channels):
        flat = v2[count].reshape(length)
        total = 0
        for row in range(length):
            total += np.int64(flat[row])
        offset = np.float32(total / length)
        for row in range(length):
            cen[count, row] = np.float32(flat[row]) - offset
    cov = np.zeros((channels, channels))
    for left in range(channels):
        for right in range(left, channels):
            cov[left, right] = _dot8(cen[left], cen[right]) / length
            cov[right, left] = cov[left, right]
    return cen.reshape(channels, height, width), cov


@njit(cache=True, nogil=True)
def cond_residuals(v2, pa, pb):
    cen, cov = _center(v2)
    channels = pa.shape[0]
    out = np.empty((channels, v2.shape[1], v2.shape[2]), np.uint16)
    buf = np.empty((v2.shape[1], v2.shape[2]), np.int32)
    for index in range(channels):
        left, right = pa[index], pb[index]
        beta = (
            np.float32(cov[left, right] / cov[right, right])
            if cov[right, right] > 0
            else np.float32(0)
        )
        _cond_one(cen, left, right, beta, buf, out[index])
    return out


@njit(cache=True, nogil=True, parallel=True)
def cond_residuals_par(v2, pa, pb):
    cen, cov = _center(v2)
    channels = pa.shape[0]
    out = np.empty((channels, v2.shape[1], v2.shape[2]), np.uint16)
    for index in prange(channels):
        left, right = pa[index], pb[index]
        beta = (
            np.float32(cov[left, right] / cov[right, right])
            if cov[right, right] > 0
            else np.float32(0)
        )
        _cond_one(
            cen,
            left,
            right,
            beta,
            np.empty((v2.shape[1], v2.shape[2]), np.int32),
            out[index],
        )
    return out


@njit(cache=True)
def pixel_stats(image):
    counts = np.zeros(65536, dtype=np.int64)
    total = np.int64(0)
    squared = np.int64(0)
    for value in image.flat:
        integer = np.int64(value)
        counts[integer] += 1
        total += integer
        squared += integer * integer
    mean = total / image.size
    cumulative = counts.cumsum()
    result = np.empty(5, dtype=np.float64)
    result[0] = mean
    result[1] = np.sqrt(max(0.0, squared / image.size - mean * mean))
    for index, fraction in enumerate((0.1, 0.5, 0.9)):
        rank = fraction * (image.size - 1)
        lower = int(rank)
        left = np.searchsorted(cumulative, lower + 1)
        right = np.searchsorted(cumulative, int(np.ceil(rank)) + 1)
        result[index + 2] = left + (rank - lower) * (right - left)
    return result


@njit(cache=True, nogil=True)
def mean_intensity(raw):
    channels, height, width = raw.shape
    means = np.empty(channels, dtype=np.float32)
    for channel in range(channels):
        total = np.int64(0)
        for row in range(height):
            for column in range(width):
                total += np.int64(raw[channel, row, column])
        means[channel] = total / (height * width)
    return means
