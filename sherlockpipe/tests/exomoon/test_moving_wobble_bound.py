"""Wobble bound modes (MOVING_WOBBLE): 'scatter' (default) and 'timing' keep the planet shift q tau within shift_max,
'free' keeps the q bounds only and 'off' fits no wobble, on the CPU kernel, the GPU kernel and the numpy reference."""
import numpy as np
import pytest

from sherlockpipe.exomoon import moving as mv
from sherlockpipe.exomoon import moving_gpu
from sherlockpipe.tests.exomoon.test_moving_gpu import scan_inputs


def test_off_fits_no_wobble():
    stub, prep, periods, taus = scan_inputs()
    prep = dict(prep, shift_max=0.0)
    _, _, _, q = stub.moving_kernel_arrays(prep, periods, 1, 16, taus)
    assert np.all(q == 0)


def test_scatter_is_the_default():
    stub, _, _, _ = scan_inputs()
    stub.ttv_measured = [0.0, 0.002, -0.002, 0.001]
    stub.ttv_precisions = [0.001, 0.001, 0.001, 0.001]
    expected = 2 * max(np.std(stub.ttv_measured), 0.001)
    assert stub.moving_wobble_shift_max() == pytest.approx(expected)
    stub.ttv_measured = [0.0]
    assert stub.moving_wobble_shift_max() == np.inf


def test_free_is_unbounded():
    stub, prep, periods, taus = scan_inputs()
    stub.MOVING_WOBBLE = "free"
    assert stub.moving_wobble_shift_max() == np.inf
    free = stub.moving_kernel_arrays(prep, periods, 1, 16, taus)
    same = stub.moving_kernel_arrays(dict(prep, shift_max=np.inf), periods, 1, 16, taus)
    for a, b in zip(free, same):
        assert np.array_equal(a, b)


def test_timing_bounds_the_planet_shift_and_the_paths_agree():
    stub, prep, periods, taus = scan_inputs()
    _, _, _, q_free = stub.moving_kernel_arrays(prep, periods, 1, 16, taus)
    shift = 0.25 * float(np.max(q_free * taus)) if np.any(q_free > 0) else 1e-4
    prep = dict(prep, shift_max=shift)
    gain, alpha, a, q = stub.moving_kernel_arrays(prep, periods, 1, 16, taus)
    assert np.all(q * taus <= shift * (1 + 1e-9))
    alphas = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    for k, (p, t) in enumerate(zip(periods, taus)):
        g, amps = stub.moving_gain(prep, *stub.moving_columns(prep, p, alphas, 1, t), tau=t)
        assert g.max() == pytest.approx(gain[k], rel=1e-7, abs=1e-12)
    if mv.njit is not None and moving_gpu.available():
        stub.moving_device = "gpu"
        gpu = stub.moving_kernel_arrays(prep, periods, 1, 16, taus)
        assert gpu[0] == pytest.approx(gain, rel=1e-9, abs=1e-12)
        assert gpu[3] == pytest.approx(q, rel=1e-9, abs=1e-15)


def test_unknown_mode_is_refused():
    stub, _, _, _ = scan_inputs()
    stub.MOVING_WOBBLE = "loose"
    with pytest.raises(ValueError):
        stub.moving_wobble_shift_max()
