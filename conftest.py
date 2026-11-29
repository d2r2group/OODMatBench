"""Shared pytest setup of `tests/`."""

import pytest


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Run `slow` tests first (stable order), so pytest-xdist starts them on separate workers
    instead of leaving one at the end of a worker's queue."""
    items.sort(key=lambda item: item.get_closest_marker("slow") is None)
