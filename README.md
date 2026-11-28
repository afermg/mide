# Mide

Segmentation-free descriptors for images. Version `0.0.3` adds optional GPU
acceleration. Version `0.0.2` packages the CPU feature extractors used in the
compression-baseline blogpost draft.

```sh
pip install 'mide==0.0.3'
```

```python
from mide import bits_per_pixel, compression_profile, intensity_profile

images = {"DNA": dna, "AGP": agp, "ER": er, "Mito": mito, "RNA": rna}
single_channel = bits_per_pixel(images["DNA"])
compression = compression_profile(images)
compression_with_means = compression_profile(images, include_mean=True)
intensity = intensity_profile(images)
hybrid = {**compression, **intensity}
```

Inputs are two-dimensional `uint16` arrays. Profiles take a mapping of channel
names to equally sized images, at least 128 × 128 pixels. Five channels give
65 compression features (70 with means), 50 intensity features, or 115 in
the hybrid. Single-channel `bits_per_pixel` also accepts smaller
images. Neither profile applies plate normalization, segments cells, nor
aggregates sites into wells.

- **Compression:** Lossless JPEG-XL, effort 1, one codec thread. Pixels are
  shifted right by four bits before encoding. At scales 2, 4 and 8, integer
  block averaging happens before the shift. The profile includes 20 multiscale
  bpp values, 20 directed cross-channel residuals at half scale, and 25 bpp
  statistics over complete 128 × 128 tiles. Use `bits_per_pixel(image, shift=0)`
  to measure the original 16-bit image. Codec versions can change bitstream
  sizes; use the checked-in `uv.lock` for the tested environment.
- **Intensity:** Mean, population standard deviation, and percentiles 10, 50,
  and 90 of raw pixels and of complete 128 × 128 tile means, per channel.
- **Accelerated CPU:** Install `mide[numba]==0.0.3` and pass `backend="numba"`
  to use the compiled kernels. For compression, this is the draft's
  MED/HybridUint entropy estimate, **not** the size of a JPEG-XL bitstream.
  `compression_profile(..., backend="numba", parallel=True)` parallelizes
  channels, tiles and residuals.

## Optional GPU backend

Install with `pip install 'mide[gpu]==0.0.3'`. The GPU backend
requires a CUDA-enabled PyTorch build and a visible NVIDIA GPU; install the
PyTorch build that matches your driver if your package index defaults to a
CPU-only or incompatible build. The default CPU backends do not import PyTorch.

```python
from mide import mean_intensity

estimated_bpp = bits_per_pixel(images["DNA"], backend="gpu")
estimated_profile = compression_profile(images, backend="gpu", include_mean=True)
mean = mean_intensity(images["DNA"], backend="gpu")
```

The GPU computes the blog benchmark's MED/HybridUint entropy estimate with its
exact token bit-length correction. Like `backend="numba"`, it estimates bpp
without encoding a JPEG-XL bitstream. The profile has the same keys and order;
float32 reduction order can cause small differences in cross-channel residual
features and means. `intensity_profile` stays CPU-only, and `parallel=True`
is still Numba-only. Inputs remain NumPy arrays, so GPU calls include host-device
transfers and may not be faster on small inputs. Use `CUDA_VISIBLE_DEVICES`
to select a GPU; `backend="gpu"` never falls back to CPU.

## Development checks

With Nix flakes enabled, run:

```sh
nix develop -c uv run --locked --only-dev nox
```

On Linux (x86-64 or ARM64) and Apple Silicon macOS, the shell supplies Python
3.11–3.14 and uv from `flake.lock`. Nox runs pytest, mypy, and Ruff using the
same `uv.lock` as GitHub Actions. Without Nix, use
`uv run --locked --only-dev nox` with those Python versions available. Append
`-s tests-3.14`, `-s mypy-3.14`, or `-s lint` to run just one session.
GPU tests are opt-in. With an idle, compatible CUDA device selected, run:

```sh
MIDE_TEST_GPU=1 uv run --locked --extra gpu --extra numba --group test pytest -q tests/test_gpu.py
```

## Release setup

- GitHub's `pypi` deployment environment requires review by `afermg` and
  allows deployments only from tags matching `v*`.
- PyPI's Trusted Publisher targets `afermg/mide`, workflow `release.yaml`,
  and environment `pypi`. No PyPI API token is needed.

Publish a GitHub Release with a `v`-prefixed tag that matches the version in
`pyproject.toml`. Approve the `pypi` deployment to upload the wheel and source
distribution.
