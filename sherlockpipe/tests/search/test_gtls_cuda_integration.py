"""Opt-in real GTLS searcher smoke test for CUDA-enabled runners."""

import os
import subprocess
import sys
import tempfile

import pytest


def test_gtls_searcher_recovers_synthetic_transit_on_cuda():
    cupy = pytest.importorskip("cupy")
    try:
        if cupy.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("GTLS integration smoke requires an available CUDA device")
    except cupy.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"GTLS integration smoke requires a working CUDA runtime: {error}")

    # A clean CuPy kernel cache avoids stale cubins from another CUDA/GPU stack.
    # Keep the actual search in a subprocess so CuPy reads this cache setting
    # before its first module import.
    smoke = r'''
import numpy as np
from sherlockpipe.search.GtlsSearcher import GtlsSearcher
from sherlockpipe.search.TlsSearcher import TlsSearcher
from sherlockpipe.tests.search.test_gtls_searcher import PERIOD, _search

gpu = _search(GtlsSearcher(), "gpu")
cpu = _search(TlsSearcher(), "cpu")
assert abs(gpu.period - PERIOD) <= 0.01, gpu.period
assert gpu.period == cpu.period, (gpu.period, cpu.period)
assert gpu.count == cpu.count, (gpu.count, cpu.count)
# The best period is refitted and measured by the same code, so these match
for name in ("t0", "depth", "depth_err", "duration", "snr", "odd_even_mismatch"):
    expected, found = getattr(cpu, name), getattr(gpu, name)
    assert abs(found - expected) <= 0.01 * abs(expected), (name, found, expected)
# The SDE comes from the GPU spectrum, whose duration grid is not the CPU one: only require a clear detection
assert gpu.sde > 7 and cpu.sde > 7, (gpu.sde, cpu.sde)
print(gpu.period, gpu.sde, cpu.sde, gpu.depth, cpu.depth, gpu.count)
'''
    environment = os.environ.copy()
    with tempfile.TemporaryDirectory(prefix="sherlock-gtls-cupy-") as cache:
        environment["CUPY_CACHE_DIR"] = cache
        completed = subprocess.run(
            [sys.executable, "-c", smoke], env=environment,
            capture_output=True, text=True, check=False,
        )
    assert completed.returncode == 0, completed.stdout + completed.stderr
