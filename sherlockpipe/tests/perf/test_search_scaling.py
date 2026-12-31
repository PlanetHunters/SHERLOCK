"""The transit search has to get faster when it is given more threads.

A timing in seconds depends on the machine; the ratio of the time with four threads to the time with one does not, and a
search that does not scale is what this test catches.
"""
import os
import time

import numpy as np
import pytest

pytestmark = [pytest.mark.perf, pytest.mark.slow]

THREADS = 4
MAX_RATIO = 0.75  # measured: 0.35 to 0.55 with four threads on an idle machine


def search(threads):
    from transitleastsquares import transitleastsquares
    rng = np.random.default_rng(1)
    time_axis = np.arange(0, 54, 2 / 1440.)
    flux = 1 + rng.normal(0, 4e-4, time_axis.size)
    flux[((time_axis - 3.1) % 7.3) < 0.12] -= 1.2e-3
    model = transitleastsquares(time_axis, flux)
    start = time.perf_counter()
    result = model.power(period_min=1.0, period_max=25.0, oversampling_factor=2, use_threads=threads,
                         show_progress_bar=False, R_star=1.0, R_star_min=0.9, R_star_max=1.1, M_star=1.0,
                         M_star_min=0.9, M_star_max=1.1, u=(0.4, 0.3), duration_grid_step=1.1)
    return time.perf_counter() - start, result.period


def test_the_search_is_faster_with_more_threads():
    cores = os.cpu_count() or 1
    if cores < THREADS:
        pytest.skip(f"needs {THREADS} cores, there are {cores}")
    load = os.getloadavg()[0]
    if load > cores / 2:
        pytest.skip(f"the machine is busy (load {load:.1f} on {cores} cores): the timing would be noise")
    search(1)  # compiles the numba functions and warms the caches, so that neither run pays for it
    serial, period_serial = search(1)
    parallel, period_parallel = search(THREADS)

    assert period_parallel == period_serial
    assert abs(period_serial - 7.3) < 0.1
    assert parallel < MAX_RATIO * serial, (f"{THREADS} threads took {parallel:.1f} s and one {serial:.1f} s: the search "
                                          f"does not scale (ratio {parallel / serial:.2f}, at most {MAX_RATIO})")
