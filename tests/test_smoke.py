"""Basic smoke test to verify VectorForge installs and imports cleanly."""

import vectorforge


def test_package_has_version() -> None:
    """Confirm the package exposes a non-empty version string."""
    assert isinstance(vectorforge.__version__, str)
    assert vectorforge.__version__ == "0.1.0"
