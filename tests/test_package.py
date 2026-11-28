from importlib.metadata import version

import mide


def test_installed_package_is_importable() -> None:
    assert mide.__name__ == "mide"
    assert version("mide")
