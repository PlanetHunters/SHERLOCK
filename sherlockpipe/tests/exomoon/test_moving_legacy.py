"""Stepwise rebuild switches (2026-12-09): with the ab633f5 behaviour of the kernel pieces (moon phase from the linear
epochs, wobble without the mid-transit shift, heuristic bounded fit), the compiled kernel still equals the numpy reference
and the GPU still equals the CPU, so each change can be validated alone; unknown switch names are refused."""
import numpy as np
import pytest

from sherlockpipe.exomoon import moving as mv
from sherlockpipe.exomoon import moving_gpu
from sherlockpipe.tests.exomoon.test_moving_model import Stub, prep_for, numpy_best


def legacy_prep(seed=2):
    rng = np.random.default_rng(seed)
    stub = Stub()
    prep = prep_for(stub, rng, centres_shift=rng.normal(0, 0.01, 8))
    prep["phase_epochs"] = np.asarray(stub.bary_t0s, float)
    prep["wob_rel"] = 0.0
    prep["exact"] = 0
    moon, _ = stub.moving_columns(prep, 2.3, np.array([1.1]), 1, 0.35)
    prep["residual"] = prep["residual"] + 2e-3 * moon[0]
    prep["right"] = prep["design"].T @ (prep["weights"] * prep["residual"])
    return stub, prep, np.linspace(1.3, 4.1, 9), np.linspace(0.2, 0.5, 9)


@pytest.mark.parametrize("sense", [1, -1])
def test_the_legacy_kernel_equals_the_numpy_reference(sense):
    if mv.njit is None:
        pytest.skip("numba not available")
    stub, prep, periods, taus = legacy_prep()
    alphas = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    kernel = stub.moving_kernel_arrays(prep, periods, sense, 16, taus)
    reference = numpy_best(stub, prep, periods, alphas, taus, sense)
    assert kernel[0] == pytest.approx(reference[0], rel=1e-7, abs=1e-9)
    assert np.array_equal(kernel[1], reference[1])


def test_the_legacy_switches_change_the_scan():
    stub, prep, periods, taus = legacy_prep()
    legacy = stub.moving_kernel_arrays(prep, periods, 1, 16, taus)
    for key in ("phase_epochs", "wob_rel", "exact"):
        prep.pop(key)
    new = stub.moving_kernel_arrays(prep, periods, 1, 16, taus)
    assert not np.allclose(legacy[0], new[0])


@pytest.mark.parametrize("sense", [1, -1])
def test_the_legacy_gpu_equals_the_cpu(sense):
    if mv.njit is None or not moving_gpu.available():
        pytest.skip("no usable GPU (numba-cuda)")
    stub, prep, periods, taus = legacy_prep()
    cpu = stub.moving_kernel_arrays(prep, periods, sense, 16, taus)
    stub.moving_device = "gpu"
    gpu = stub.moving_kernel_arrays(prep, periods, sense, 16, taus)
    assert gpu[0] == pytest.approx(cpu[0], rel=1e-9, abs=1e-12)
    assert np.array_equal(gpu[1], cpu[1])


def test_unknown_switches_are_refused():
    stub = Stub()
    stub.moving_legacy = ("speed", "nonsense")
    with pytest.raises(ValueError):
        stub.moving_legacy_set()
