"""The moving-moon model (2026-12-09 review fixes, validated one by one on the stepwise benchmark): the compiled kernel
equals the numpy reference (moon averaged over the exposure), the bounded two-amplitude fit finds the exact maximum of
its region, the wobble column moves the planet with the moon phase, the moon keeps its own clock, and it crosses at the
speed of the model planet."""
import numpy as np
import pytest

from sherlockpipe.exomoon import moving as mv
from sherlockpipe.exomoon.moving import MovingMoonSearch


class Stub(MovingMoonSearch):
    def __init__(self, n_epochs=8):
        self.planet_t0, self.planet_period, self.red_noise_factor = 5.0, 60.0, 1.3
        self.bary_t0s = list(self.planet_t0 + self.planet_period * np.arange(n_epochs))
        self.ttvs = [0.0] * n_epochs
        self.moving_phases, self.moving_adaptive_phases, self.moving_max_phases = 16, False, 128
        self.moving_sense = (1,)
        self.moving_retro_min_speed = 0.0
        self.planet_duration = 0.4


def prep_for(stub, rng, centres_shift=None, baseline="none"):
    """A synthetic prepared curve: 8 epochs, a box-like planet, the six shared planet columns and a depth per epoch
    (plus, with baseline 'offset' or 'offset_slope', a per-epoch offset and slope, the shared offset zeroed as in
    `moving_prepare`), some points with a long exposure (3 moon subsamples)."""
    n_e = len(stub.bary_t0s)
    epochs = np.asarray(stub.bary_t0s, float) + (0.0 if centres_shift is None else np.asarray(centres_shift))
    dt = np.tile(np.linspace(-1.0, 1.0, 80), n_e)
    epoch_of = np.repeat(np.arange(n_e), 80)
    model = np.where(np.abs(dt) < 0.2, 1.0, 0.0)
    shared = np.column_stack([np.ones_like(dt), np.gradient(model) * 10, model * 0.5, model * dt ** 2,
                              model * (1 - np.abs(dt)), model * dt ** 4])
    local = [model * 0.3]
    if baseline != "none":
        shared[:, 0] = 0.0
        local.append(np.ones_like(dt))
        if baseline == "offset_slope":
            local.append(dt.copy())
    local = np.column_stack(local)
    design = MovingMoonSearch.moving_dense_design(shared, local, epoch_of, n_e)
    w = np.full(len(dt), 1e6)
    r = rng.normal(0, 1e-3, len(dt))
    inv = np.linalg.pinv(design.T @ (design * w[:, None]))
    right = design.T @ (w * r)
    expo = np.where(epoch_of % 2 == 0, 0.0, 0.02)
    nsub = np.clip(np.ceil(expo / MovingMoonSearch.MOVING_EXPOSURE_STEP), 1, mv.MAX_SUBSAMPLES).astype(np.int64)
    return dict(epochs=epochs, epoch_of=epoch_of, dt=dt, expo=expo, nsub=nsub, weights=w, residual=r, design=design,
                shared=shared, local=local, normal_inverse=inv, right=right, t0_column=shared[:, 1], speed=5.0,
                impact=0.1, u=(0.4, 0.2), k2_max=4e-3, q_max=0.3, q_per_k15=2e3)


def numpy_best(stub, prep, periods, alphas, taus, sense):
    """Best gain, phase index and amplitudes per period from the numpy reference (dense projection)."""
    out = []
    for period, tau in zip(periods, taus):
        gains, amps = stub.moving_gain(prep, *stub.moving_columns(prep, period, alphas, sense, tau))
        j = int(np.argmax(gains))
        out.append((gains[j], j, amps[j, 0], amps[j, 1]))
    return [np.array(v) for v in zip(*out)]


@pytest.mark.parametrize("baseline", ["none", "offset", "offset_slope"])
@pytest.mark.parametrize("sense", [1, -1])
def test_the_kernel_equals_the_numpy_reference(sense, baseline):
    if mv.njit is None:
        pytest.skip("numba not available")
    rng = np.random.default_rng(2)
    stub = Stub()
    prep = prep_for(stub, rng, centres_shift=rng.normal(0, 0.01, 8), baseline=baseline)
    # a moon signal so that the amplitudes are not all at the bounds
    moon, _ = stub.moving_columns(prep, 2.3, np.array([1.1]), sense, 0.35)
    prep["residual"] = prep["residual"] + 2e-3 * moon[0]
    prep["right"] = prep["design"].T @ (prep["weights"] * prep["residual"])
    periods, taus = np.linspace(1.3, 4.1, 9), np.linspace(0.2, 0.5, 9)
    alphas = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    kernel = stub.moving_kernel_arrays(prep, periods, sense, 16, taus)
    reference = numpy_best(stub, prep, periods, alphas, taus, sense)
    assert kernel[0] == pytest.approx(reference[0], rel=1e-7, abs=1e-9)
    assert np.array_equal(kernel[1], reference[1])
    assert kernel[2] == pytest.approx(reference[2], rel=1e-5, abs=1e-12)


def test_the_bounded_fit_finds_the_maximum_of_its_region():
    """Against a fine grid of the feasible region {0 <= a <= a_max, 0 <= q <= min(q_max, q_per a^1.5)}: never below
    it (the heuristic before 2026-12-09 returned 0 in about 5 % of cases with a positive optimum)."""
    rng = np.random.default_rng(7)
    a_max, q_max, q_per = 4e-3, 0.3, 2e3
    a = np.linspace(0, a_max, 401)
    q = np.linspace(0, q_max, 401)
    aa, qq = np.meshgrid(a, q, indexing="ij")
    feasible = qq <= np.minimum(q_max, q_per * aa ** 1.5) + 1e-15
    short = 0
    for _ in range(300):
        m = rng.normal(size=(2, 2))
        m = m @ m.T + 0.05 * np.eye(2)
        m00, m11, m01 = m[0, 0] * 1e6, m[1, 1] * 1e-2, m[0, 1] * 1e2
        if m00 * m11 - m01 * m01 <= 0:
            continue
        v0, v1 = rng.normal(0, 3e3), rng.normal(0, 3e-2)
        g, best_a, best_q = mv._bounded_best(m00, m11, m01, v0, v1, a_max, q_max, q_per)
        grid = np.where(feasible, 2 * (aa * v0 + qq * v1) - (aa * aa * m00 + 2 * aa * qq * m01 + qq * qq * m11),
                        -np.inf)
        assert g >= grid.max() - 1e-9 * max(1.0, abs(grid.max()))
        assert 0 <= best_a <= a_max and 0 <= best_q <= min(q_max, q_per * best_a ** 1.5) * (1 + 1e-9) + 1e-15
        short += g < grid.max() * (1 - 1e-6)
    assert short == 0


def test_the_wobble_column_moves_the_planet_with_the_moon_phase():
    """The wobble column is the planet displaced opposite the moon, -dF/dt0 tau cos(alpha + s phi(t)), also at
    mid-transit: the measured mid-time the planet sits at is pulled by a moon dip near the transit, and this column, tied
    to the moon phase, takes the pull back (2026-12-09 stepwise benchmark: the column of the change during the transit
    only lost 5-20 % of the injected-moon SNR)."""
    stub = Stub()
    prep = prep_for(stub, np.random.default_rng(1))
    prep["t0_column"] = np.ones_like(prep["dt"])
    alphas, period, tau = np.array([0.3, 2.0]), 2.0, 0.4
    _, wobble = stub.moving_columns(prep, period, alphas, 1, tau)
    theta_e = ((np.asarray(prep["epochs"]) - stub.planet_t0) % period) / period * 2 * np.pi
    phase = alphas[:, None] + theta_e[prep["epoch_of"]][None, :] + 2 * np.pi * prep["dt"][None, :] / period
    assert np.allclose(wobble, -tau * np.cos(phase))

def test_the_moon_phase_follows_the_planet_mid_times():
    """The moon keeps its own clock: its phase at an epoch is that of the planet mid-time used, so a planet that
    arrives late finds its moon further along (2026-12-09; the linear ephemeris before)."""
    stub = Stub()
    rng = np.random.default_rng(3)
    shift = np.zeros(8)
    shift[3] = 0.05
    late = prep_for(stub, rng, centres_shift=shift)
    on_time = dict(late, epochs=np.asarray(stub.bary_t0s, float))
    moon_late, _ = stub.moving_columns(late, 0.7, np.array([0.0]), 1, 0.3)
    moon_on_time, _ = stub.moving_columns(on_time, 0.7, np.array([0.0]), 1, 0.3)
    epoch3 = late["epoch_of"] == 3
    assert np.array_equal(moon_late[:, ~epoch3], moon_on_time[:, ~epoch3])
    assert not np.allclose(moon_late[:, epoch3], moon_on_time[:, epoch3])


def test_long_exposures_average_the_moon_dip():
    stub = Stub()
    prep = prep_for(stub, np.random.default_rng(4))
    instant = dict(prep, expo=np.zeros_like(prep["expo"]), nsub=np.ones_like(prep["nsub"]))
    moon, _ = stub.moving_columns(prep, 2.0, np.array([0.5]), 1, 0.3)
    moon0, _ = stub.moving_columns(instant, 2.0, np.array([0.5]), 1, 0.3)
    long_points = prep["nsub"] > 1
    assert np.array_equal(moon[:, ~long_points], moon0[:, ~long_points])
    assert not np.allclose(moon[:, long_points], moon0[:, long_points])
    assert moon.sum() == pytest.approx(moon0.sum(), rel=0.05)   # smoothing keeps the dip's area


def test_the_moon_crosses_at_the_speed_of_the_model_planet(tmp_path):
    """The moon crosses the star along the chord and at the speed of the planet model the search subtracts (impact with
    e and w, speed 2 sqrt((1+k)^2 - b^2) / T14 of that model), whatever the catalog duration says (2026-12-09: the
    catalog speed with the fitted impact made the model moon 1.5 times too fast on Kepler-1808 b)."""
    from sherlockpipe.tests.exomoon import test_search_integrity as guard
    t0s, time, flux, flux_err, duration, _ = guard.planet_curve(3)
    emls = guard.build(flux, time, flux_err, tmp_path, t0s, duration, exposure_time='auto')
    emls.planet_ecc, emls.planet_arg_periastron = 0.3, 90.0
    params = emls.null_planet_params()
    params.t0 = 0.0
    speed, impact = emls.moving_planet_geometry(params)
    assert impact == pytest.approx(params.a * np.cos(np.deg2rad(params.inc)) * (1 - 0.3 ** 2) / (1 + 0.3))
    dt = np.linspace(-1.0, 1.0, 400001)
    model = emls.transit_model(params, dt, None).light_curve(params)
    inside = dt[model < 1.0]
    t14 = inside.max() - inside.min()
    chord = np.sqrt((1 + params.rp) ** 2 - impact ** 2)
    assert 2 * chord / speed == pytest.approx(t14, rel=0.01)


def test_the_epoch_baseline_removes_a_per_epoch_offset():
    """2026-12-12: a per-epoch offset in the residual (the detrending of an active star leaves them) is fitted by the
    baseline columns and leaves no moon signal, while with one shared offset the moon takes part of it."""
    if mv.njit is None:
        pytest.skip("numba not available")
    rng = np.random.default_rng(5)
    stub = Stub()
    gains = {}
    for baseline in ("none", "offset_slope"):
        prep = prep_for(stub, rng, baseline=baseline)
        offsets = np.array([3e-3, -2e-3, 1e-3, -3e-3, 2e-3, -1e-3, 3e-3, -2e-3])
        prep["residual"] = rng.normal(0, 1e-4, len(prep["dt"])) + offsets[prep["epoch_of"]] + 1e-3 * prep["dt"]
        prep["right"] = prep["design"].T @ (prep["weights"] * prep["residual"])
        periods, taus = np.linspace(1.3, 4.1, 9), np.linspace(0.2, 0.5, 9)
        gains[baseline] = float(np.max(stub.moving_kernel_arrays(prep, periods, 1, 16, taus)[0]))
    assert gains["offset_slope"] < 0.01 * gains["none"]
