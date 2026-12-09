"""The moving-moon search end to end (2026-12-09, EMLS without the template search): the detection, its nulls and
false-alarm probabilities, the spectrum of the detection statistic in the figures and report, and the diagnostics of
the selected hypothesis from the moving model."""
import os

import numpy as np
import pytest

from sherlockpipe.tests.exomoon import test_search_integrity as guard


@pytest.fixture(scope='module')
def reported_moving(tmp_path_factory):
    t0s, time, flux, flux_err, duration, params = guard.planet_curve(3)
    flux = guard.with_moon(flux, time, t0s, params, 3.0)
    emls = guard.build(flux, time, flux_err, tmp_path_factory.mktemp('moving_report'), t0s, duration,
                       exposure_time='auto', null_runs=12, null_stop_fap=None)
    emls.run(plot=True, report=True)
    return emls


def test_the_spectrum_is_that_of_the_detection_statistic(reported_moving):
    emls = reported_moving
    periods, snr = emls.moving_snr_spectrum
    at_best = snr[int(np.argmin(np.abs(periods - emls.moving_result["period"])))]
    assert at_best == pytest.approx(emls.moving_result["snr"], rel=1e-12)
    assert np.nanmax(snr) == pytest.approx(emls.moving_result["snr"], rel=1e-12)  # every period scored exactly
    assert emls.report_state["moving_spectrum"]["period"] == emls.moving_result["period"]
    assert os.path.exists(os.path.join(emls.object_dir, "search_overview.png")) and emls.report_path is not None


def test_the_report_decides_on_the_detection_statistic(reported_moving):
    from sherlockpipe.exomoon import report
    emls = reported_moving
    assert report.detection_snr(emls) == emls.detection_statistic == emls.moving_result["snr"] == emls.max_snr
    assert report.derive(emls)["decision"] == report.decision_level(emls.detection_statistic,
                                                                    report.detection_fap(emls))


def test_the_diagnostics_describe_the_selected_moving_hypothesis(reported_moving):
    emls = reported_moving
    fit = emls.moving_fit
    assert emls.recovered_period == emls.moving_result["period"] and emls.recovered_alpha == emls.moving_result["alpha"]
    # the reported radius is the measured one (the moon amplitude without its bounds); inside the range both agree
    assert emls.best_snr_radius == pytest.approx(fit["radius_measured"])
    assert fit["radius"] == pytest.approx(np.sqrt(fit["k2"]) * emls.star_radius / guard.R_earth_to_R_sun)
    assert -1.0 <= emls.absorbed_fraction <= 2.0
    assert len(emls.recovered_t0s) == len(emls.bary_t0s) == len(emls.epoch_stats)
    covered = [s for s in emls.epoch_stats if s["moon_t0"] is not None]
    assert covered and all(s["snr"] is not None for s in covered)
    # leaving one epoch out of a moon seen in every epoch keeps most of the signal
    assert emls.single_event is False and emls.loo_snr_min > 0.5 * emls.detection_statistic
    assert 0.0 <= emls.planet_overlap_fraction <= 1.0
    assert set(emls.planet_shape_corrections) >= {"offset", "t0_minutes", "a_over_rstar_fraction", "u1", "u2"}


def test_decisions_follow_the_false_alarm_probability_alone():
    from sherlockpipe.exomoon import report
    assert report.decision_level(4.0, 0.005) == "candidate"      # no SNR floor once the nulls calibrate the SNR
    assert report.decision_level(4.0, 0.03) == "weak candidate"
    assert report.decision_level(9.0, 0.2) == "none"
    assert report.decision_level(6.0, None) == "pre-candidate" and report.decision_level(4.0, None) == "none"


def test_a_deep_moon_does_not_change_the_weight_scale(tmp_path):
    """The error-bar scale of the moving search comes from the data outside the moon windows, so a deep dip inside
    them (a large moon) keeps the weights the moonless curve gets. Measured inside the windows, such a dip inflated the
    scale and cut its own SNR by up to 2.7 times while the nulls kept theirs (2026-12-09, Kepler injections)."""
    from sherlockpipe.tests.exomoon.test_planet_fit import curve, emls_for, planet_params, t14
    truth = planet_params()
    plain = curve(truth, epochs=12, noise=1e-4)
    dip = lambda time, t0: 1 - 2e-3 * (np.abs(time - t0 - 0.12) < 0.08)   # 20 sigma, a third of the window points
    deep = curve(truth, epochs=12, noise=1e-4, extra=dip)
    weights = []
    for name, data in (("plain", plain), ("deep", deep)):
        (tmp_path / name).mkdir()
        emls = emls_for(tmp_path / name, data, t14(truth), skip_fold_fit=True, exposure_time=None)
        emls.subtract_planet_transit(*plain[1:])          # the same planet stage for both curves
        weights.append(emls.moving_prepare(*data[1:])["weights"])
    assert np.allclose(weights[0], weights[1], rtol=1e-12)
    assert np.median(weights[0]) == pytest.approx(1e8, rel=0.1)       # 1 / noise^2: the error bars are right here
