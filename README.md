# Mide

Segmentation-free descriptors for images. Version `0.0.2` packages the CPU
feature extractors used in the compression-baseline blogpost draft.

```sh
pip install 'mide==0.0.2'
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
- **Accelerated CPU:** Install `mide[numba]==0.0.2` and pass `backend="numba"`
  to use the compiled kernels. For compression, this is the draft's
  MED/HybridUint entropy estimate, **not** the size of a JPEG-XL bitstream.
  `compression_profile(..., backend="numba", parallel=True)` parallelizes
  channels, tiles and residuals. The experimental GPU timing code is not
  part of this release.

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

## Release setup

- GitHub's `pypi` deployment environment requires review by `afermg` and
  allows deployments only from tags matching `v*`.
- PyPI's Trusted Publisher targets `afermg/mide`, workflow `release.yaml`,
  and environment `pypi`. No PyPI API token is needed.

Publish a GitHub Release with a `v`-prefixed tag that matches the version in
`pyproject.toml`. Approve the `pypi` deployment to upload the wheel and source
distribution.
