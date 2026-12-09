"""templates=False (2026-12-08, the default with moving_moon): the template grid of the real search is scored only
at the moving-moon period. The detection statistic, the nulls and every false-alarm probability must not change."""
import os

import numpy as np
import pytest

from sherlockpipe.tests.exomoon import test_search_integrity as guard


def moving_run(tmp_path, **kwargs):
    t0s, time, flux, flux_err, duration, params = guard.planet_curve(3)
    flux = guard.with_moon(flux, time, t0s, params, 3.0)
    emls = guard.build(flux, time, flux_err, tmp_path, t0s, duration, exposure_time='auto', moving_moon=True,
                       null_runs=12, null_stop_fap=None, **kwargs)
    emls.run()
    return emls


@pytest.fixture(scope='module')
def full_and_skipped(tmp_path_factory):
    full = moving_run(tmp_path_factory.mktemp('templates_full'), templates=True)
    skipped = moving_run(tmp_path_factory.mktemp('templates_skipped'))  # the default with moving_moon
    return full, skipped


def test_skipping_the_template_grid_keeps_the_detection(full_and_skipped):
    full, skipped = full_and_skipped
    assert full.template_grid_skipped is False and skipped.template_grid_skipped is True
    assert skipped.moving_result == full.moving_result
    assert skipped.detection_statistic == pytest.approx(full.detection_statistic, rel=1e-12)
    assert skipped.null_snrs == pytest.approx(full.null_snrs, rel=1e-12)
    for name in ("fap", "fap_upper", "fap_empirical", "fap_combined"):
        assert getattr(skipped, name) == pytest.approx(getattr(full, name), rel=1e-12), name
    assert skipped.detected == full.detected


def test_the_template_diagnostics_describe_the_moving_hypothesis(full_and_skipped):
    _, skipped = full_and_skipped
    evaluated = skipped.grid_evaluated
    columns = np.flatnonzero(evaluated.any(axis=0))
    assert len(columns) == 1  # one period of the grid scored, at its phases
    assert np.isfinite(skipped.max_snr) and skipped.max_sde is None
    # the selected template hypothesis is at the grid period nearest the moving-moon period
    assert abs(np.log(skipped.recovered_period / skipped.moving_result["period"])) < 0.05
    assert len(skipped.recovered_t0s) == len(skipped.bary_t0s)


def test_the_default_follows_the_moving_search(tmp_path):
    t0s, time, flux, flux_err, duration, _ = guard.planet_curve(3)
    assert guard.build(flux, time, flux_err, tmp_path, t0s, duration, exposure_time='auto').templates is True
    assert guard.build(flux, time, flux_err, tmp_path, t0s, duration, exposure_time='auto',
                       moving_moon=True).templates is False


def test_templates_false_needs_the_moving_search(tmp_path):
    t0s, time, flux, flux_err, duration, _ = guard.planet_curve(3)
    with pytest.raises(ValueError, match='moving_moon'):
        guard.build(flux, time, flux_err, tmp_path, t0s, duration, exposure_time='auto', templates=False)


@pytest.fixture(scope='module')
def reported_moving(tmp_path_factory):
    t0s, time, flux, flux_err, duration, params = guard.planet_curve(3)
    flux = guard.with_moon(flux, time, t0s, params, 3.0)
    emls = guard.build(flux, time, flux_err, tmp_path_factory.mktemp('moving_report'), t0s, duration,
                       exposure_time='auto', moving_moon=True, null_runs=12, null_stop_fap=None)
    emls.run(plot=True, report=True)
    return emls


def test_the_figures_show_the_moving_spectrum(reported_moving):
    """With the moving search, the spectrum drawn is that of the detection statistic, the moving SNR (2026-12-09:
    the report drew the template SNR as the detection statistic, against the thresholds of the moving nulls)."""
    emls = reported_moving
    periods, snr = emls.moving_snr_spectrum
    at_best = snr[int(np.argmin(np.abs(periods - emls.moving_result["period"])))]
    assert at_best == pytest.approx(emls.moving_result["snr"], rel=1e-9)
    assert np.nanmax(snr) >= emls.moving_result["snr"] - 1e-9  # every period scored exactly
    assert emls.report_state["moving_spectrum"]["period"] == emls.moving_result["period"]
    assert os.path.exists(os.path.join(emls.object_dir, "search_overview.png")) and emls.report_path is not None


def test_the_report_decides_on_the_detection_statistic(reported_moving):
    from sherlockpipe.exomoon import report
    emls = reported_moving
    assert report.detection_snr(emls) == emls.detection_statistic == emls.moving_result["snr"]
    assert report.derive(emls)["decision"] == report.decision_level(emls.detection_statistic, emls.fap_combined)


def test_the_spectrum_comes_from_the_search_itself(full_and_skipped):
    _, skipped = full_and_skipped  # run() without plot or report: every period is scored once, by the search
    periods, snr = skipped.moving_snr_spectrum
    assert np.nanmax(snr) == pytest.approx(skipped.moving_result["snr"], rel=1e-12)
