import os
import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("PAPER_DATA_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="needs datasets: set PAPER_DATA_TESTS=1 (paths in data_paths.json)")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)
