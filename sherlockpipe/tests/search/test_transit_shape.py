import numpy as np
import pytest

from sherlockpipe.search.transit_shape import measure_duration, remeasure_transits

PERIOD, T0 = 3.69, 1.0


def light_curve(duration, ingress_fraction, depth=2e-3, noise=2e-4, seed=1):
    time = np.arange(0, 54, 2 / 1440)
    distance = np.abs((time - T0 + PERIOD / 2) % PERIOD - PERIOD / 2)
    shape = np.clip((duration / 2 - distance) / (ingress_fraction * duration), 0, 1)
    return time, 1 - depth * shape + np.random.default_rng(seed).normal(0, noise, len(time))


@pytest.mark.parametrize("ingress_fraction", [0.1, 0.5])
@pytest.mark.parametrize("guess_factor", [0.7, 1.0, 1.8])
def test_the_duration_is_measured_from_a_wrong_first_guess(ingress_fraction, guess_factor):
    time, flux = light_curve(0.05, ingress_fraction)
    measured = measure_duration(time, flux, PERIOD, T0, 0.05 * guess_factor)
    assert measured == pytest.approx(0.05, rel=0.15)


def test_without_a_dip_the_first_guess_is_kept():
    time = np.arange(0, 54, 2 / 1440)
    assert measure_duration(time, np.ones(len(time)), PERIOD, T0, 0.05) == 0.05


class Results(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def test_the_depths_follow_the_measured_duration():
    time, flux = light_curve(0.05, 0.1)
    mids = T0 + PERIOD * np.arange(15)
    results = remeasure_transits(Results(period=PERIOD, T0=T0, duration=0.09, transit_times=list(mids), snr=0.0), time, flux)
    # the mean depth of the trapezoid: 2e-3 on its flat part, half of it on the ramps
    assert np.nanmean(1 - results.transit_depths) == pytest.approx(1.8e-3, rel=0.1)
    assert results.distinct_transit_count == np.isfinite(results.transit_depths).sum()
    assert results.odd_even_mismatch < 4
    assert results.snr > 20
