from itertools import permutations

import imagecodecs
import numpy as np
import pytest

from mide import bits_per_pixel, compression_profile, intensity_profile, mean_intensity

CHANNELS = ("DNA", "AGP", "ER", "Mito", "RNA")
STATS = ("mean", "sd", "p10", "p50", "p90")


def test_bits_per_pixel_matches_effort_one_jpegxl():
    image = np.arange(32768, dtype=np.uint16).reshape(128, 256)[:, ::2]
    for shift in (0, 4):
        encoded = imagecodecs.jpegxl_encode(
            np.ascontiguousarray(image >> shift),
            lossless=True,
            effort=1,
            numthreads=1,
        )
        assert bits_per_pixel(image, shift=shift) == len(encoded) * 8 / image.size


def test_five_channel_profile_schema_and_quantization():
    rng = np.random.default_rng(41)
    image = rng.integers(0, 4096, size=(259, 257), dtype=np.uint16) << 4
    images = {
        "DNA": image,
        "AGP": image.copy(),
        "ER": np.zeros_like(image),
        "Mito": np.flipud(image),
        "RNA": np.fliplr(image),
    }
    values = compression_profile(images, include_mean=True)
    assert list(values) == (
        [f"bpp_s{scale}_{channel}" for scale in (1, 2, 4, 8) for channel in CHANNELS]
        + [
            f"cond_{target}_given_{source}"
            for target, source in permutations(CHANNELS, 2)
        ]
        + [f"tile_{statistic}_{channel}" for statistic in STATS for channel in CHANNELS]
        + [f"meanint_{channel}" for channel in CHANNELS]
    )
    assert values["meanint_DNA"] == mean_intensity(image)
    assert values["bpp_s1_DNA"] == bits_per_pixel(image)
    reduced = (image[:256, :256].reshape(32, 8, 32, 8).sum(axis=(1, 3)) >> 6).astype(
        np.uint16
    )
    assert values["bpp_s8_DNA"] == bits_per_pixel(reduced)
    assert values["cond_DNA_given_AGP"] == bits_per_pixel(
        np.zeros((129, 128), dtype=np.uint16), shift=0
    )
    assert values["cond_ER_given_DNA"] == values["cond_DNA_given_AGP"]
    first, second, third, fourth = [
        bits_per_pixel(image[row : row + 128, column : column + 128])
        for row in (0, 128)
        for column in (0, 128)
    ]
    assert values["tile_p10_DNA"] == np.percentile([first, second, third, fourth], 10)


def test_parallel_numba_and_single_thread_have_same_features():
    rng = np.random.default_rng(43)
    image = rng.integers(0, 65536, size=(129, 257), dtype=np.uint16)
    images = {"DNA": image, "ER": image[:, ::-1]}
    serial = compression_profile(images, backend="numba", include_mean=True)
    parallel = compression_profile(
        images, backend="numba", include_mean=True, parallel=True
    )
    assert len(serial) == 22
    assert serial == pytest.approx(parallel, abs=1e-12)
    assert serial["bpp_s1_DNA"] == bits_per_pixel(image, backend="numba")
    assert serial["meanint_DNA"] == mean_intensity(image, backend="numba")
    assert len(compression_profile({"DNA": image}, backend="numba")) == 9
    assert bits_per_pixel(np.zeros((128, 128), np.uint16), backend="numba") == 0


def test_intensity_profile_raw_pixels_and_cropped_tiles():
    image = np.full((129, 257), 9, dtype=np.uint16)
    image[:128, :128] = 2
    image[:128, 128:256] = 4
    values = intensity_profile({"DNA": image})
    assert len(values) == 10
    assert values["pixel_mean_DNA"] == image.mean()
    assert values["pixel_sd_DNA"] == image.std()
    assert values["tileint_mean_DNA"] == 3
    assert values["tileint_sd_DNA"] == 1
    assert values["tileint_p10_DNA"] == 2.2
    assert values == pytest.approx(
        intensity_profile({"DNA": image}, backend="numba"), abs=1e-12
    )


def test_profiles_require_matching_uint16_images_with_a_full_tile():
    image = np.zeros((128, 128), dtype=np.uint16)
    for profile in (compression_profile, intensity_profile):
        with pytest.raises(ValueError, match="full 128"):
            profile({"DNA": image[:127]})
        with pytest.raises(ValueError, match="same shape"):
            profile({"DNA": image, "ER": np.zeros((128, 129), dtype=np.uint16)})
    with pytest.raises(ValueError, match="uint16"):
        bits_per_pixel(image.astype(np.uint8))
