"""bkwebapp tests. Tests marked `integration` read the real data: config.ini (found as the app finds it, see
bkanalysis.config.config_helper.config_source, so BK_DATA_ROOT applies) and DATA_PATH/data_manager.csv. They are
skipped where that data isn't available (CI). To run them, e.g. against PROD, read-only:

    BK_DATA_ROOT=/mnt/finance DATA_PATH=/mnt/finance/output pytest tests/webapp
"""

import os

import pytest

from bkanalysis.config import config_helper as ch


def _missing_data():
    """Why the real data isn't available, or None when it is."""
    if not os.path.isfile(ch.config_source()):
        return f"no config at {os.path.abspath(ch.config_source())}"
    data_path = os.getenv("DATA_PATH", "/data")
    for name in ("data_manager.csv", "data_market.csv"):  # both read by initialize_managers
        if not os.path.isfile(os.path.join(data_path, name)):
            return f"no {name} in {os.path.abspath(data_path)}"
    return None


def pytest_collection_modifyitems(config, items):
    reason = _missing_data()
    if reason is None:
        return
    skip = pytest.mark.skip(reason=f"needs the real data (set BK_DATA_ROOT and DATA_PATH): {reason}")
    for item in items:
        if item.get_closest_marker("integration") is not None and "tests/webapp" in item.nodeid:
            item.add_marker(skip)
