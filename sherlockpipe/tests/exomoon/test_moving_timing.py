"""Planet-timing check of the moving-moon hypothesis (2026-12-06; bounded by the moon 2026-12-13).

The moving search takes the moon from the photometry alone (each planet at its measured mid-time), so a heavy
moon's barycentre wobble is absorbed by the timing; the check fits the wobble that the moon found can make (bounded as
in the photometric fit) to the measured offsets and tests it against their scatter, and `combined_false_alarm` joins it
with the photometric value.
"""
import numpy as np
import pytest

from sherlockpipe.exomoon.moving import MovingMoonSearch
from sherlockpipe.exomoon.nulls import NullDistribution


class Stub(MovingMoonSearch, NullDistribution):
    """The attributes the check reads, without a light curve: the wobble bounds of a prepared curve and a fixed moon
    offset tau."""

    def __init__(self, ttvs, n_epochs, planet_period=50.0, tau=0.2, q_max=0.5, q_per_k15=2e4):
        self.planet_t0, self.planet_period = 10.0, planet_period
        self.bary_t0s = list(self.planet_t0 + np.arange(n_epochs) * planet_period)
        self.ttvs = list(ttvs)
        self.moving_sense = (1, -1)
        self.moving_prep = {"q_max": q_max, "q_per_k15": q_per_k15, "shift_max": np.inf}
        self._tau = tau

    def moving_tau(self, prep, period):
        return self._tau


def wobble(stub, period, alpha, sense, amplitude):
    """Planet offsets (days) of the wobble column for a moon (period, alpha, sense)."""
    epochs = np.asarray(stub.bary_t0s)
    phase = ((epochs - stub.planet_t0) % period) / period * 2 * np.pi
    return -amplitude * np.cos(alpha + sense * phase)


def result(period, alpha, sense, k2=4e-3):
    return {"snr": 5.0, "period": period, "alpha": alpha, "sense": sense, "k2": k2}


def test_a_moon_heavy_enough_for_its_planet_timing_passes():
    rng = np.random.default_rng(3)
    stub = Stub([0.0] * 12, 12)
    ttvs = wobble(stub, 2.37, 1.1, 1, 30 / 1440) + rng.normal(0, 2 / 1440, 12) + 0.004 + 1e-4 * np.arange(12)
    stub.ttvs = list(ttvs)
    check = stub.moving_timing_check(result(2.37, 1.1, 1))     # q cap 0.5 x tau 0.2 d = 144 min
    assert check["amplitude_max_minutes"] > 30
    assert check["r2"] > 0.9
    assert check["p"] < 0.01
    assert check["amplitude_minutes"] == pytest.approx(30, rel=0.2)


def test_a_moon_too_small_for_the_timing_is_not_confirmed_by_it():
    """The same 30-min pattern, but a moon whose largest wobble is 1 min: the timing cannot confirm it (Kepler-90 e,
    Kepler-20 d and KOI-1790.01 became weak candidates this way with a free amplitude)."""
    rng = np.random.default_rng(3)
    stub = Stub([0.0] * 12, 12, q_per_k15=1.0)
    stub.ttvs = list(wobble(stub, 2.37, 1.1, 1, 30 / 1440) + rng.normal(0, 2 / 1440, 12))
    k2 = (1 / 1440 / 0.2) ** (2 / 3)   # q_per_k15 k2^1.5 tau = 1 min
    check = stub.moving_timing_check(result(2.37, 1.1, 1, k2=k2))
    assert check["amplitude_max_minutes"] == pytest.approx(1.0, rel=1e-6)
    assert check["amplitude_minutes"] <= 1.0 + 1e-9
    assert check["free_amplitude_minutes"] == pytest.approx(30, rel=0.2)
    assert check["p"] > 0.05


def test_the_check_is_calibrated_against_companion_timing():
    """Hypotheses unrelated to the timing (a companion's sinusoid plus noise, any moon size): p uniform or
    conservative, no more small values than chance (binomial 99.9 % bound) at 5 % and 10 %."""
    rng = np.random.default_rng(5)
    ps = []
    for trial in range(300):
        n = int(rng.integers(6, 18))
        stub = Stub([0.0] * n, n)
        epochs = np.arange(n)
        companion = rng.uniform(5, 200) / 1440 * np.sin(2 * np.pi * epochs / rng.uniform(4, 30) + rng.uniform(0, 6.3))
        stub.ttvs = list(companion + rng.normal(0, 2 / 1440, n))
        hypothesis = result(float(np.exp(rng.uniform(np.log(0.3), np.log(15)))), rng.uniform(0, 2 * np.pi),
                            int(rng.choice([1, -1])), k2=float(rng.uniform(1e-5, 4e-3)))
        ps.append(stub.moving_timing_check(hypothesis)["p"])
    ps = np.asarray(ps)
    for level, bound in ((0.05, 30), (0.10, 46)):
        assert np.sum(ps < level) <= bound


def test_too_few_epochs_no_result_or_no_prepared_curve_give_no_check():
    stub = Stub([0.001, -0.002, 0.0, 0.003], 4)
    assert stub.moving_timing_check(result(2.0, 0.0, 1)) is None
    stub = Stub([0.001] * 8, 8)
    assert stub.moving_timing_check(None) is None
    stub.moving_prep = None
    assert stub.moving_timing_check(result(2.0, 0.0, 1)) is None


def test_the_combination_keeps_a_photometric_detection_and_adds_the_timing_evidence():
    stub = Stub([0.0] * 8, 8)
    stub.moving_timing = None
    assert stub.combined_false_alarm(0.004) == 0.004                 # no check: the photometric value
    stub.moving_timing = {"p": 1.0}
    assert stub.combined_false_alarm(0.004) == pytest.approx(0.008)  # no timing evidence: x2, never lost
    stub.moving_timing = {"p": 0.002}
    assert stub.combined_false_alarm(0.03) < 0.01                    # timing evidence lifts a marginal moon
    assert stub.combined_false_alarm(None) is None
