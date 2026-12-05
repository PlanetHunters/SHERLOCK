"""Test configuration shared by sherlockpipe/tests and sherlockpipe/regression_tests.

Tiers (select them with -m):

* ``pytest``                              the fast offline tier, what the CI runs on every pull request.
* ``pytest -m "network and not slow"``    the online checks.
* ``pytest sherlockpipe/regression_tests`` the end-to-end checks of the commands.
* ``pytest -m unit``                       only the unit tests; a test with no type marker is a unit test.

Tests that need an online service carry ``@pytest.mark.network``. They are skipped, not failed, when the service cannot
be reached, so that an outage of MAST or Vizier does not block a release. Their delay between requests, to be kind with
the services, is ``SHERLOCK_TEST_NETWORK_DELAY`` seconds (2 by default).
"""
import os
import socket
import time

import pytest

from sherlockpipe.tests.service_errors import is_service_error

NETWORK_HOSTS = (("mast.stsci.edu", 443), ("exofop.ipac.caltech.edu", 443))
_reachability = {}


def _reachable(host, port):
    key = (host, port)
    if key not in _reachability:
        try:
            with socket.create_connection(key, timeout=5):
                _reachability[key] = True
        except OSError:
            _reachability[key] = False
    return _reachability[key]


TYPES = ("integration", "e2e", "smoke", "regression", "perf")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if os.sep + "regression_tests" + os.sep in str(item.fspath):
            item.add_marker(pytest.mark.e2e)
            item.add_marker(pytest.mark.slow)
        if not any(item.get_closest_marker(kind) for kind in TYPES):
            item.add_marker(pytest.mark.unit)


@pytest.fixture(autouse=True)
def _network_tests_are_polite_and_skip_when_offline(request):
    if request.node.get_closest_marker("network") is None:
        yield
        return
    unreachable = [host for host, port in NETWORK_HOSTS if not _reachable(host, port)]
    if unreachable:
        pytest.skip("online service not reachable: " + ", ".join(unreachable))
    delay = float(os.environ.get("SHERLOCK_TEST_NETWORK_DELAY", "2"))
    if delay > 0:
        time.sleep(delay)
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """A test marked network that fails with an error of the network or of the service is a skip, not a failure."""
    outcome = yield
    report = outcome.get_result()
    if call.when == "call" and report.failed and call.excinfo is not None \
            and item.get_closest_marker("network") is not None and is_service_error(call.excinfo.value):
        report.outcome = "skipped"
        report.longrepr = (str(item.fspath), item.location[1] or 0,
                           f"Skipped: online service error ({type(call.excinfo.value).__name__}): {call.excinfo.value}")


OI_COLUMNS = ["Object Id", "OI", "Epoch (BJD)", "Period (days)", "Duration (hours)", "Depth (ppm)"]


@pytest.fixture(autouse=True)
def _tests_that_are_not_network_do_not_download_the_objects_of_interest(request, monkeypatch):
    """Building a Sherlock object loads the TOIs, KOIs and EPICs, which are downloaded into ~/.sherlockpipe when they are not there.
    A machine that has run SHERLOCK has them and the tests never noticed; a clean one (the CI) has not, and the pull request gate
    forbids the network. A test that needs the real tables is marked network and gets them."""
    if request.node.get_closest_marker("network") is not None:
        yield
        return
    import pandas as pd
    from sherlockpipe.search.sherlock import Sherlock

    def load_without_download(self, refresh_ois, refresh_force, refresh_clean):
        self.ois = pd.DataFrame(columns=OI_COLUMNS)
        return self

    monkeypatch.setattr(Sherlock, "load_ois", load_without_download)
    yield
