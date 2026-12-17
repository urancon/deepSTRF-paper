import os
import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("DEEPSTRF_DATA"):
        return
    skip = pytest.mark.skip(reason="set DEEPSTRF_DATA to run tests that need datasets")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)
