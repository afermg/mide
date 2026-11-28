# Mide

Segmentation-free descriptors for images. The first release is planned to
include compression bits per pixel and intensity statistics.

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

- GitHub: create a `pypi` deployment environment with `afermg` as a required
  reviewer and allow deployments only from tags matching `v*`.
- PyPI: add a GitHub Actions Trusted Publisher to the **existing** `mide`
  project, with owner `afermg`, repository `mide`, workflow `release.yaml`,
  and environment `pypi`. No PyPI API token is needed.

Once the descriptors are ready, publish a GitHub Release with a `v`-prefixed
tag that matches the version in `pyproject.toml`. Approve the `pypi`
deployment to upload the wheel and source distribution.
