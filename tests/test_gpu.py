import os
import subprocess
import sys

import numpy as np
import pytest

from mide import bits_per_pixel, compression_profile, mean_intensity

requires_gpu = pytest.mark.skipif(
    os.environ.get("MIDE_TEST_GPU") != "1", reason="Set MIDE_TEST_GPU=1 to test CUDA"
)


def test_cpu_backends_do_not_require_torch():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.util
import sys

import numpy as np

sys.modules['torch'] = None
import mide

image = np.zeros((2, 3), dtype=np.uint16)
assert mide.bits_per_pixel(image) > 0
assert mide.mean_intensity(image) == 0
if importlib.util.find_spec('numba') is not None:
    assert mide.bits_per_pixel(image, backend='numba') == 0
try:
    mide.bits_per_pixel(image, backend='gpu')
except ImportError as error:
    assert 'mide[gpu]' in str(error)
else:
    raise AssertionError('Missing PyTorch was not reported')
""",
        ],
        check=True,
    )


@requires_gpu
def test_gpu_bits_per_pixel_edges_and_hybrid_uint():
    for value, expected in [(0, 0), (7, 0), (8, 3), (32, 5), (2048, 11), (65535, 15)]:
        image = np.array([[value]], dtype=np.uint16)
        assert bits_per_pixel(image, backend="gpu", shift=0) == expected

    for shape in [(1, 2), (2, 1)]:
        image = np.array([0, 32], dtype=np.uint16).reshape(shape)
        assert bits_per_pixel(image, backend="gpu", shift=0) == 3.5
        assert bits_per_pixel(image, backend="gpu") == 1

    random = np.random.default_rng(42)
    image = random.integers(0, 65536, size=(35, 39), dtype=np.uint16)[::2, ::-2]
    image.flags.writeable = False
    for shift in (0, 4, 10, 15):
        assert bits_per_pixel(image, backend="gpu", shift=shift) == pytest.approx(
            bits_per_pixel(image, backend="numba", shift=shift), abs=1e-12, rel=0
        )


@requires_gpu
def test_gpu_profile_matches_numba():
    random = np.random.default_rng(43)
    image = random.integers(0, 65536, size=(259, 261), dtype=np.uint16)
    images = {
        "DNA": image,
        "AGP": image.copy(),
        "ER": np.zeros_like(image),
        "Mito": image[::-1],
        "RNA": image[:, ::-1],
    }
    expected = compression_profile(images, backend="numba", include_mean=True)
    actual = compression_profile(images, backend="gpu", include_mean=True)
    assert len(actual) == 70
    assert list(actual) == list(expected)
    for name, reference in expected.items():
        if name.startswith("cond_"):
            assert actual[name] == pytest.approx(reference, abs=1e-3, rel=0), name
        elif name.startswith("meanint_"):
            assert actual[name] == pytest.approx(reference, rel=1e-6), name
        else:
            assert actual[name] == pytest.approx(reference, abs=1e-12, rel=0), name
    assert actual["cond_DNA_given_AGP"] == 0
    assert actual["meanint_RNA"] == mean_intensity(images["RNA"], backend="gpu")


@requires_gpu
def test_gpu_single_channel_profile_and_mean():
    image = np.full((129, 131), 65535, dtype=np.uint16)
    assert mean_intensity(image, backend="gpu") == 65535
    assert mean_intensity(image[:1, :1], backend="gpu") == 65535
    image[128, :] = 0
    image = image[:, ::-1]
    assert mean_intensity(image, backend="gpu") == pytest.approx(
        mean_intensity(image), rel=1e-6
    )
    actual = compression_profile({"DNA": image}, backend="gpu")
    assert len(actual) == 9
    assert actual["bpp_s1_DNA"] == bits_per_pixel(image, backend="gpu")
    assert actual["bpp_s1_DNA"] > actual["tile_mean_DNA"]
    assert actual["tile_sd_DNA"] == 0


@requires_gpu
def test_gpu_backend_does_not_fall_back_to_cpu(monkeypatch):
    from mide.intensity import _gpu_backend

    monkeypatch.setattr(_gpu_backend().torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA-enabled PyTorch"):
        mean_intensity(np.zeros((1, 1), dtype=np.uint16), backend="gpu")
