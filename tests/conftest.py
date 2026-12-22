import pytest

from oqe.elmer import elmer_available


def pytest_configure(config):
    config.addinivalue_line("markers", "elmer: needs ElmerSolver/ElmerGrid (field-solver integration test)")


def pytest_collection_modifyitems(config, items):
    if elmer_available():
        return
    skip = pytest.mark.skip(reason="Elmer not installed")
    for item in items:
        if "elmer" in item.keywords:
            item.add_marker(skip)
