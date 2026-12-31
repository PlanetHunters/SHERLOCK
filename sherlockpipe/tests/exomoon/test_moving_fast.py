"""The fast search gives the results of the plain one: the null searches (`moving_best_snr`) return the best SNR of the
full scan, the exact scan equals the original kernel, and the compiled period grid, biweight trend, Gumbel fit and
restricted planet model equal the versions they replace."""
import batman
import numpy as np
import pytest
from scipy import stats

from sherlockpipe.exomoon import moving as mv
from sherlockpipe.exomoon.biweight import biweight_trend
from sherlockpipe.exomoon.gumbel import gumbel_fit, gumbel_sf
from sherlockpipe.exomoon.transit_fits import TransitFits
from sherlockpipe.tests.exomoon.test_moving_model import Stub, prep_for

pytestmark = pytest.mark.skipif(mv.njit is None, reason="numba not available")


class Search(Stub):
    """The scan of the stub planet on a grid of its own (no star or planet masses needed)."""

    def __init__(self, senses=(1,), periods=6000):
        super().__init__()
        self.moving_sense, self.grid = senses, np.geomspace(0.6, 12.0, periods)

    def moving_grid(self, max_period, tau_widest=None):
        return self.grid, None

    def moving_taus(self, prep, periods):
        return 0.25 * np.asarray(periods) ** (2 / 3)


@pytest.mark.parametrize("signal", [0.0, 1e-3])
@pytest.mark.parametrize("baseline, senses", [("offset_slope", (1,)), ("offset_slope", (1, -1)), ("none", (1,))])
def test_the_fast_null_search_returns_the_best_snr_of_the_full_scan(signal, baseline, senses):
    search = Search(senses)
    search.moving_adaptive_phases, search.moving_phases = True, 8
    for seed in range(4):
        rng = np.random.default_rng(seed)
        prep = dict(prep_for(search, rng, baseline=baseline), max_period=12.0, tau_widest=1.3)
        moon, _ = search.moving_columns(prep, 2.3, np.array([1.1]), 1, 0.35)
        prep["residual"] = prep["residual"] + signal * moon[0]
        prep["right"] = prep["design"].T @ (prep["weights"] * prep["residual"])
        for order in (np.arange(8), rng.permutation(8)):
            shuffled = dict(prep, epochs=prep["epochs"][order])
            shuffled.pop("_schur", None)
            assert search.moving_best_snr(shuffled) == pytest.approx(search.moving_scan(shuffled)["snr"], rel=1e-8)


def test_the_exact_scan_equals_the_original_kernel():
    search = Search()
    prep = prep_for(search, np.random.default_rng(4), baseline="offset_slope")
    periods = search.grid[::60]
    taus = search.moving_taus(prep, periods)
    fast = search.moving_kernel_arrays(prep, periods, 1, 32, taus)
    search.moving_fast = False
    plain = search.moving_kernel_arrays(prep, periods, 1, 32, taus)
    assert fast[0] == pytest.approx(plain[0], rel=1e-7, abs=1e-9)
    assert np.array_equal(fast[1], plain[1])
    assert fast[2] == pytest.approx(plain[2], rel=1e-5, abs=1e-12)


@pytest.mark.parametrize("adaptive", [True, False])
def test_the_compiled_period_grid_equals_the_python_loop(monkeypatch, adaptive):
    stub = Stub()
    stub.moving_adaptive_phases, stub.moving_phases = adaptive, 8
    stub.max_moon_density, stub.planet_mass_grid, stub.planet_radius, stub.max_radius = 5.5, [100.0], 10.0, 2.0
    stub.compute_min_moon_period = lambda *args: 0.31
    compiled, _ = stub.moving_grid(25.0, 2.4)
    monkeypatch.setattr(mv, "njit", None)
    loop, _ = stub.moving_grid(25.0, 2.4)
    assert len(compiled) == len(loop)
    assert compiled == pytest.approx(loop, rel=1e-13)


def reference_biweight_trend(time, flux, window_length, mask):
    """The trend of wotan 1.9 point by point, as the definition says: the biweight iteration on the usable points of the
    window [t - window / 2, t + window / 2) of the segment, whose last point is never used."""
    trend = np.full(len(time), np.nan)
    valid = np.flatnonzero(~np.isnan(time * flux))
    used = np.ones(len(time), bool) if mask is None else ~mask
    for segment in np.split(valid, np.flatnonzero(np.diff(time[valid]) > window_length / 2) + 1):
        for i in segment[used[segment]]:
            start = np.searchsorted(time[segment], time[i] - window_length / 2)
            end = min(np.searchsorted(time[segment], time[i] + window_length / 2), len(segment) - 1)
            data = flux[segment[start:end]][used[segment[start:end]] & (flux[segment[start:end]] > -1e-12)]
            if len(data) == 0:
                continue
            centre, previous, move = np.median(data), np.median(data), np.inf
            mad = np.median(np.abs(data - centre))
            while mad > 0 and abs(move) > 1e-6:
                distance = data - centre
                x = distance / (5 * mad)
                weight = np.where(np.abs(x) < 1, (1 - x ** 2) ** 2, 0)
                centre += np.sum(distance * weight) / np.sum(weight)
                move, previous = previous - centre, centre
            trend[i] = centre
    return trend


@pytest.mark.parametrize("cadence, window", [(2 / 1440, 1.0), (30 / 1440, 1.5)])
@pytest.mark.parametrize("masked", [None, 0.4, 3.0])
def test_the_biweight_trend_equals_the_reference(cadence, window, masked):
    rng = np.random.default_rng(1)
    time = np.concatenate([np.arange(0, 6, cadence), np.arange(8, 12, cadence), np.arange(12.3, 15, cadence)])
    flux = 1 + 3e-3 * np.sin(time) + rng.normal(0, 5e-4, len(time))
    flux[rng.integers(0, len(flux), 20)] += 0.01
    flux[::50] = np.round(flux[::50], 3)
    flux[7] = np.nan
    mask = None if masked is None else np.abs(time - 4) < masked
    expected = reference_biweight_trend(time, flux, window, mask)
    trend = biweight_trend(time, flux, window, mask)
    outside = np.ones(len(time), bool) if mask is None else ~mask
    assert np.array_equal(np.isnan(trend[outside]), np.isnan(expected[outside]))
    # to rounding: the planet fit amplifies a difference in a few targets
    np.testing.assert_allclose(trend[outside], expected[outside], rtol=0, atol=2e-15)


@pytest.mark.parametrize("seed", range(6))
def test_a_moon_hidden_by_the_planet_at_every_transit_is_not_missed(seed):
    """With a period that fits a whole number of times in the planet's, the moon can cross with the planet at every
    epoch. The planet columns then absorb nearly all of it and the tables are least exact there: the search has to
    score those hypotheses point by point."""
    search = Search()
    search.moving_adaptive_phases, search.moving_phases = True, 8
    search.grid = np.unique(np.r_[search.grid, search.planet_period / np.arange(5, 60)])
    rng = np.random.default_rng(seed)
    prep = dict(prep_for(search, rng, baseline="offset_slope"), max_period=12.0, tau_widest=1.3)
    period = search.planet_period / (8 + seed)
    tau = search.moving_taus(prep, [period])[0]
    moon, _ = search.moving_columns(prep, period, np.array([np.pi / 2]), 1, tau)
    design, w = prep["design"], prep["weights"]
    left = moon[0] - design @ (prep["normal_inverse"] @ (design.T @ (w * moon[0])))
    assert np.sum(w * left ** 2) < 0.1 * np.sum(w * moon[0] ** 2)    # the planet hides it
    # only what the planet leaves of it, strong enough to be the best hypothesis
    prep["residual"] = prep["residual"] + 8 * left / np.sqrt(np.sum(w * left ** 2))
    prep["right"] = design.T @ (w * prep["residual"])
    prep["k2_max"] = 1.0
    best = search.moving_scan(prep)
    turns = search.planet_period / best["period"]
    assert turns == pytest.approx(round(turns), abs=1e-2)    # hidden too: all these periods look the same
    assert search.moving_best_snr(prep) == pytest.approx(best["snr"], rel=1e-8)


def test_the_gumbel_fit_equals_scipy():
    rng = np.random.default_rng(3)
    for _ in range(100):
        sample = rng.gumbel(3, rng.uniform(0.05, 2), rng.integers(8, 100))
        sample = rng.choice(sample, len(sample))
        assert gumbel_fit(sample) == pytest.approx(stats.gumbel_r.fit(sample), rel=1e-10)
        assert gumbel_sf(7.0, 3.0, 0.4) == pytest.approx(stats.gumbel_r.sf(7.0, 3.0, 0.4), rel=1e-12)


@pytest.mark.parametrize("ecc, omega", [(0.0, 90.0), (0.3, 20.0), (0.6, 200.0)])
@pytest.mark.parametrize("exposure", [None, 0.02, "mixed"])
def test_the_planet_model_near_the_transit_is_the_whole_model(ecc, omega, exposure):
    params = batman.TransitParams()
    params.t0, params.per, params.rp, params.a, params.inc, params.ecc, params.w = 7.0, 40.0, 0.08, 60.0, 89.6, ecc, omega
    params.u, params.limb_dark = [0.4, 0.2], "quadratic"
    time = np.linspace(5.0, 9.0, 3000)
    if exposure == "mixed":
        exposure = np.where(time < 7.1, 0.0, 0.02)
    from sherlockpipe.exomoon.exposure import ExposureHandling

    class Fits(TransitFits, ExposureHandling):
        pass

    reach = Fits.transit_reach(params, 2.0, exposure)
    assert reach < 1.0
    for shift in (0.0, 0.05, -0.13):
        params.t0 = 7.0 + shift
        whole = Fits.transit_model(params, time, exposure).light_curve(params)
        assert np.array_equal(Fits.near_transit_flux(params, time, exposure, reach), whole)
