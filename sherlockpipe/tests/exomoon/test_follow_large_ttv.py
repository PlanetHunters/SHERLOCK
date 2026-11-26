"""follow_large_ttv: the planet stage follows a timing variation of hours (2026-11-26).

On Kepler-538 b with an injected 240-min companion TTV and no moon, the timing pre-pass measured
mid-times with an RMS of 137 min but chose no timing model: the sinusoid periods started at twice the
median spacing of the measured epochs, 1.5 planet periods with every other epoch missing, so the
180-d alias could not be fitted. The fold stayed on the linear ephemeris, T14 6.7 h -> 12.3 h, the
epochs beyond the +-T14 / 2 mid-time bracket were dropped, and a moon took the residual (FAP 0.011).
"""
import numpy as np
import pytest

from sherlockpipe.exomoon import ExoMoonLeastSquares
from sherlockpipe.tests.exomoon.test_audit_fixes import PERIOD
from sherlockpipe.tests.exomoon.test_planet_fit import CADENCE, curve, emls_for, planet_params, t14

MINUTE = 1 / 1440


def test_the_sinusoid_reaches_twice_the_period_when_epochs_are_missing():
    rng = np.random.default_rng(11)
    numbers = np.arange(17, dtype=float)
    times = numbers * PERIOD
    signal = 200 * MINUTE * np.sin(2 * np.pi * times / (2.2 * PERIOD) + 0.4)
    precisions = np.full(17, 3 * MINUTE)
    oc = signal + rng.normal(0, 1, 17) * precisions
    measured = np.array([0, 1, 3, 4, 6, 8, 9, 11, 12, 14, 15])  # the Kepler-538 b pattern: median gap 1.5

    old = ExoMoonLeastSquares.fit_timing_model(times[measured], numbers[measured], oc[measured],
                                               precisions[measured], times, numbers)
    new = ExoMoonLeastSquares.fit_timing_model(times[measured], numbers[measured], oc[measured],
                                               precisions[measured], times, numbers, spacing_from_all=True)

    assert old["name"] != "sinusoid" or old["period"] > 2.9 * PERIOD
    assert new["name"] == "sinusoid" and new["period"] == pytest.approx(2.2 * PERIOD, rel=0.03)
    assert np.max(np.abs(new["centres"] - signal)) < 10 * MINUTE


def test_without_missing_epochs_the_grid_is_the_same():
    rng = np.random.default_rng(12)
    numbers = np.arange(20, dtype=float)
    times = numbers * PERIOD
    precisions = np.full(20, 0.5 * MINUTE)
    oc = 20 * MINUTE * np.sin(2 * np.pi * times / (7.3 * PERIOD)) + rng.normal(0, 1, 20) * precisions
    old = ExoMoonLeastSquares.fit_timing_model(times, numbers, oc, precisions, times, numbers)
    new = ExoMoonLeastSquares.fit_timing_model(times, numbers, oc, precisions, times, numbers, spacing_from_all=True)
    assert old["name"] == new["name"] == "sinusoid"
    assert old["period"] == new["period"] and np.array_equal(old["centres"], new["centres"])


def large_ttv_fixture():
    """A TTV of 0.8 T14 (about 4 h) with a period of 2.3 planet periods, 20 epochs at SNR 30."""
    truth = planet_params()
    duration = t14(truth)
    noise = np.sqrt(duration / CADENCE) * truth.rp ** 2 / 30
    epochs = 20
    shifts = 0.8 * duration * np.sin(2 * np.pi * np.arange(epochs) * PERIOD / (2.3 * PERIOD) + 0.3)
    return truth, duration, shifts, curve(truth, epochs=epochs, noise=noise, shifts=shifts, seed=13)


def planet_stage(tmp_path, data, duration, follow):
    emls = emls_for(tmp_path, data, duration, follow_large_ttv=follow)
    emls.measure_epoch_offsets(*data[1:])
    emls.subtract_planet_transit(*data[1:])
    return emls


def test_a_ttv_of_hours_keeps_the_fold_unsmeared(tmp_path):
    truth, duration, shifts, data = large_ttv_fixture()

    off = planet_stage(tmp_path, data, duration, follow=False)
    on = planet_stage(tmp_path, data, duration, follow=True)

    # The pre-pass offsets reach the TTV instead of stopping at T14 / 4.
    offsets = np.array([on.epoch_offsets[n] for n in sorted(on.epoch_offsets)])
    assert np.max(np.abs(offsets - shifts)) < 15 * MINUTE
    assert np.max(np.abs([off.epoch_offsets[n] for n in off.epoch_offsets])) <= duration / 4 + 1e-12
    assert on.prepass_timing["passes"] >= 2
    # The fold that sets the planet shape is not smeared, and every epoch keeps its fit.
    assert on.planet_duration == pytest.approx(duration, rel=0.05)
    assert not on.epochs_dropped_fit
    # Without it the epochs beyond the +-T14 / 2 mid-time bracket are dropped at their t0 bound.
    assert len(off.epochs_dropped_fit) >= 2
    assert len(on.ttvs) == len(shifts)
    assert np.sqrt(np.mean(np.square(np.array(on.ttvs) - shifts))) < 5 * MINUTE


def test_switched_off_it_keeps_the_previous_pre_pass(tmp_path):
    truth, duration, shifts, data = large_ttv_fixture()
    emls = emls_for(tmp_path, data, duration, follow_large_ttv=False)
    emls.measure_epoch_offsets(*data[1:])
    assert emls.prepass_timing is not None and "passes" not in emls.prepass_timing
