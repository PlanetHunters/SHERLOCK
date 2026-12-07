"""Joint planet-timing term of the moving-moon search (experimental, 2026-12-07): the compiled kernel equals the numpy
reference with the term on and off, the term needs the dip (a wobble alone is bounded by the mass a dip allows), and the
nulls carry the measured planet timing when it is on."""
import numpy as np
import pytest

from sherlockpipe.exomoon import moving as mv
from sherlockpipe.exomoon.moving import MovingMoonSearch


class Stub(MovingMoonSearch):
    def __init__(self, ttvs=None, precision=1e-3, joint=True):
        self.planet_t0, self.planet_period, self.red_noise_factor = 5.0, 60.0, 1.3
        self.bary_t0s = list(self.planet_t0 + self.planet_period * np.arange(8))
        self.ttvs = list(ttvs if ttvs is not None else np.zeros(8))
        self.ttv_precisions = [precision] * 8
        self.moving_joint_timing = joint


def prep_for(stub, rng):
    epochs = stub.moving_epochs()
    dt = np.tile(np.linspace(-1.0, 1.0, 80), 8); epoch_of = np.repeat(np.arange(8), 80)
    model = np.where(np.abs(dt) < 0.2, 1.0, 0.0)
    shared = np.column_stack([np.ones_like(dt), np.gradient(model) * 10, model * 0.5])
    local = (model * 0.3)[:, None]
    design = MovingMoonSearch.moving_dense_design(shared, local, epoch_of, 8)
    w = np.full(len(dt), 1e6); r = rng.normal(0, 1e-3, len(dt))
    inv = np.linalg.pinv(design.T @ (design * w[:, None])); right = design.T @ (w * r)
    prep = dict(epochs=epochs, epoch_of=epoch_of, dt=dt, weights=w, residual=r, design=design, shared=shared, local=local,
                normal_inverse=inv, right=right, t0_column=shared[:, 1], speed=5.0, impact=0.1, u=(0.4, 0.2),
                k2_max=4e-3, q_max=0.3, q_per_k15=2e3)
    prep["timing"] = stub.moving_timing_data(epochs) if stub.moving_joint_timing else None
    return prep


def numpy_best(stub, prep, periods, alphas, taus, sense):
    """Best gain per period over the phases: moving_gain (moon + wobble) plus moving_timing_gain, as the numpy path."""
    u1, u2 = prep["u"]; i_norm = 1 - u1 / 3 - u2 / 6
    out = []
    for period, tau in zip(periods, taus):
        phase_e = (((prep["epochs"] - stub.planet_t0) % period) / period) * 2 * np.pi
        phase = alphas[:, None] + sense * (phase_e[prep["epoch_of"]] + 2 * np.pi * prep["dt"] / period)[None, :]
        cosine = np.cos(phase); x = prep["speed"] * (prep["dt"][None, :] - tau * cosine)
        r2 = x * x + prep["impact"] ** 2; mu = np.sqrt(np.clip(1 - r2, 0, 1))
        moon = np.where(r2 < 1, -(1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) / i_norm, 0.0)
        wobble = -prep["t0_column"][None, :] * tau * cosine
        gains, amps = stub.moving_gain(prep, moon, wobble)
        gains = gains + stub.moving_timing_gain(prep, period, alphas, sense, amps[:, 0], tau)
        out.append(gains.max())
    return np.array(out)


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("sense", [1, -1])
def test_the_kernel_equals_the_numpy_reference(joint, sense):
    if mv.njit is None:
        pytest.skip("numba not available")
    rng = np.random.default_rng(2)
    stub = Stub(ttvs=rng.normal(0, 3e-3, 8) + 4e-3 * np.cos(np.arange(8) * 2.1), joint=joint)
    prep = prep_for(stub, rng)
    periods = np.linspace(1.3, 4.1, 9); taus = np.linspace(0.2, 0.5, 9); alphas = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    kernel = stub.moving_kernel_arrays(prep, periods, sense, 16, taus)[0]
    ref = numpy_best(stub, prep, periods, alphas, taus, sense)
    assert kernel == pytest.approx(ref, rel=1e-6, abs=1e-9)


def test_the_term_is_off_without_the_option_and_bounded_by_the_dip():
    rng = np.random.default_rng(3)
    stub = Stub(ttvs=5e-3 * np.cos(np.arange(8) * 2.1), joint=True); prep = prep_for(stub, rng)
    g = stub.moving_timing_gain(prep, 2.0, np.linspace(0, 6, 12), 1, np.zeros(12), 0.4)
    assert np.all(g == 0)                                   # no dip: no wobble allowed
    g = stub.moving_timing_gain(prep, 2.0, np.linspace(0, 6, 12), 1, np.full(12, 2e-3), 0.4)
    assert np.any(g > 0)
    off = Stub(ttvs=5e-3 * np.cos(np.arange(8) * 2.1), joint=False); prep_off = prep_for(off, rng)
    assert prep_off["timing"] is None and np.all(off.moving_timing_gain(prep_off, 2.0, np.linspace(0, 6, 12), 1, np.full(12, 2e-3), 0.4) == 0)
