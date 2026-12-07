"""Planet-timing check of the moving-moon hypothesis (2026-12-06).

The moving search takes the moon from the photometry alone (each planet at its measured mid-time), so a heavy
moon's barycentre wobble is absorbed by the timing; the check asks whether the moon found predicts that timing,
against random hypotheses on the same times, and `combined_false_alarm` joins it with the photometric value.
"""
import numpy as np
import pytest

from sherlockpipe.exomoon.moving import MovingMoonSearch
from sherlockpipe.exomoon.nulls import NullDistribution


class Stub(MovingMoonSearch, NullDistribution):
    """The attributes the check reads, without a light curve."""

    def __init__(self, ttvs, n_epochs, planet_period=50.0, seed=0, draws=2000):
        self.planet_t0, self.planet_period = 10.0, planet_period
        self.bary_t0s = list(self.planet_t0 + np.arange(n_epochs) * planet_period)
        self.ttvs = list(ttvs)
        self.null_seed, self.moving_timing_draws, self.moving_sense = seed, draws, (1, -1)


def wobble(stub, period, alpha, sense, amplitude):
    """Planet offsets (days) of the wobble column for a moon (period, alpha, sense)."""
    epochs = np.asarray(stub.bary_t0s)
    phase = ((epochs - stub.planet_t0) % period) / period * 2 * np.pi
    return -amplitude * np.cos(alpha + sense * phase)


def result(period, alpha, sense, low=0.3, high=15.0):
    return {"snr": 5.0, "period": period, "alpha": alpha, "sense": sense, "period_range": [low, high]}


def test_a_moon_that_predicts_its_planet_timing_passes():
    rng = np.random.default_rng(3)
    stub = Stub([0.0] * 12, 12)
    ttvs = wobble(stub, 2.37, 1.1, 1, 30 / 1440) + rng.normal(0, 2 / 1440, 12) + 0.004 + 1e-4 * np.arange(12)
    stub.ttvs = list(ttvs)
    check = stub.moving_timing_check(result(2.37, 1.1, 1))
    assert check["r2"] > 0.9
    assert check["p"] < 0.01
    assert check["amplitude_minutes"] == pytest.approx(30, rel=0.2)


def test_the_check_does_not_need_nulls_to_be_calibrated():
    """A hypothesis unrelated to the timing (another planet's sinusoid, or noise) gives p uniform."""
    rng = np.random.default_rng(5)
    ps = []
    for trial in range(300):
        n = int(rng.integers(6, 18))
        stub = Stub([0.0] * n, n, seed=trial, draws=400)
        epochs = np.arange(n)
        companion = rng.uniform(5, 200) / 1440 * np.sin(2 * np.pi * epochs / rng.uniform(4, 30) + rng.uniform(0, 6.3))
        stub.ttvs = list(companion + rng.normal(0, 2 / 1440, n))
        hypothesis = result(float(np.exp(rng.uniform(np.log(0.3), np.log(15)))), rng.uniform(0, 2 * np.pi),
                            int(rng.choice([1, -1])))
        ps.append(stub.moving_timing_check(hypothesis)["p"])
    ps = np.asarray(ps)
    # Uniform or conservative: no more small values than chance (binomial 99.9 % bound) at 5 % and 10 %.
    for level, bound in ((0.05, 30), (0.10, 46)):
        assert np.sum(ps < level) <= bound


def test_too_few_epochs_or_no_result_give_no_check():
    stub = Stub([0.001, -0.002, 0.0, 0.003], 4)
    assert stub.moving_timing_check(result(2.0, 0.0, 1)) is None
    stub = Stub([0.001] * 8, 8)
    assert stub.moving_timing_check(None) is None


def test_the_combination_keeps_a_photometric_detection_and_adds_the_timing_evidence():
    stub = Stub([0.0] * 8, 8)
    stub.moving_timing = None
    assert stub.combined_false_alarm(0.004) == 0.004                 # no check: the photometric value
    stub.moving_timing = {"p": 1.0}
    assert stub.combined_false_alarm(0.004) == pytest.approx(0.008)  # no timing evidence: x2, never lost
    stub.moving_timing = {"p": 0.002}
    assert stub.combined_false_alarm(0.03) < 0.01                    # timing evidence lifts a marginal moon
    assert stub.combined_false_alarm(None) is None


def test_the_timing_selects_the_photometric_candidate_it_matches():
    """Among photometric candidates, the one whose wobble pattern matches the timing is selected; the best keeps
    half of the weight, so a match of the best is barely penalised."""
    rng = np.random.default_rng(11)
    stub = Stub([0.0] * 12, 12, draws=4000)
    true = dict(period=3.11, alpha=2.0, sense=1, snr=9.0)
    stub.ttvs = list(wobble(stub, true["period"], true["alpha"], 1, 25 / 1440) + rng.normal(0, 2 / 1440, 12))
    best = result(5.3, 0.4, 1); best["snr"] = 10.0
    others = [dict(period=float(P), alpha=float(a), sense=1, snr=8.0) for P, a in zip(rng.uniform(0.5, 12, 8), rng.uniform(0, 6, 8))]
    check = stub.moving_timing_check(best, others[:4] + [true] + others[4:])
    sel = check["selected"]
    assert sel["period"] == pytest.approx(true["period"])
    assert sel["candidates"] == 10
    assert sel["p_weighted"] == pytest.approx(min(1.0, sel["p"] * 2 * 9))   # weight 0.5 / 9 for a non-best candidate
    assert sel["p_weighted"] < 0.05
    # the best matching the timing: weight 1/2
    stub.ttvs = list(wobble(stub, 5.3, 0.4, 1, 25 / 1440) + rng.normal(0, 2 / 1440, 12))
    check = stub.moving_timing_check(best, others)
    assert check["selected"]["index"] == 0 and check["selected"]["p_weighted"] == pytest.approx(min(1.0, 2 * check["p"]))
