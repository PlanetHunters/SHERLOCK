"""Optional GPU moving scan (2026-12-08): it equals the compiled CPU kernel when a GPU is usable, a GPU error falls back
to the CPU with the same results, and the CPU stays the default."""
import numpy as np
import pytest

from sherlockpipe.exomoon import moving as mv
from sherlockpipe.exomoon import moving_gpu
from sherlockpipe.tests.exomoon.test_moving_model import Stub, prep_for


def scan_inputs(seed=2, baseline="none"):
    rng = np.random.default_rng(seed)
    stub = Stub()
    prep = prep_for(stub, rng, baseline=baseline)
    periods = np.linspace(1.3, 4.1, 9)
    taus = np.linspace(0.2, 0.5, 9)
    return stub, prep, periods, taus


def test_the_cpu_is_the_default():
    stub, prep, _, _ = scan_inputs()
    assert stub.moving_use_gpu(prep) is False


@pytest.mark.parametrize("baseline", ["none", "offset_slope"])
@pytest.mark.parametrize("sense", [1, -1])
def test_the_gpu_equals_the_cpu(sense, baseline):
    if mv.njit is None or not moving_gpu.available():
        pytest.skip("no usable GPU (numba-cuda)")
    stub, prep, periods, taus = scan_inputs(baseline=baseline)
    cpu = stub.moving_kernel_arrays(prep, periods, sense, 16, taus)
    stub.moving_device = "gpu"
    assert stub.moving_use_gpu(prep)
    gpu = stub.moving_kernel_arrays(prep, periods, sense, 16, taus)
    assert gpu[0] == pytest.approx(cpu[0], rel=1e-9, abs=1e-12)
    assert np.array_equal(gpu[1], cpu[1])
    assert gpu[2] == pytest.approx(cpu[2], rel=1e-9, abs=1e-15)
    assert gpu[3] == pytest.approx(cpu[3], rel=1e-9, abs=1e-15)


def test_a_gpu_error_falls_back_to_the_cpu(monkeypatch):
    if mv.njit is None:
        pytest.skip("numba not available")
    stub, prep, periods, taus = scan_inputs()
    cpu = stub.moving_kernel_arrays(prep, periods, 1, 16, taus)

    def broken(*args, **kwargs):
        raise RuntimeError("CUDA_ERROR_UNKNOWN")

    monkeypatch.setitem(moving_gpu._STATE, "checked", True)
    monkeypatch.setitem(moving_gpu._STATE, "ok", True)
    monkeypatch.setattr(moving_gpu, "scan_kernel_gpu", broken)
    stub.moving_device = "gpu"
    fallback = stub.moving_kernel_arrays(prep, periods, 1, 16, taus)
    assert fallback[0] == pytest.approx(cpu[0], rel=1e-12)
    assert moving_gpu.available() is False      # the process stays on the CPU afterwards
    assert stub.moving_use_gpu(prep) is False
