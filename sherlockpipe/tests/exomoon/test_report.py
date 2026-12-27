"""Vetting report of an EMLS run (`sherlockpipe.exomoon.report`): its flag measurements, its guards and one run.

The report is an output only: it must never change the search, and nothing inside it may stop a run.
"""
import logging
import os
from types import SimpleNamespace

import numpy as np
import pytest

from sherlockpipe.exomoon import ExoMoonLeastSquares
from sherlockpipe.exomoon import report
from sherlockpipe.tests.exomoon import test_search_integrity as guard
from sherlockpipe.tests.exomoon.test_detection import continuous_curve


def pdf_pages(path):
    with open(path, 'rb') as file:
        content = file.read()
    return content.count(b'/Type /Page') - content.count(b'/Type /Pages')


# --- decision level ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('snr, fap_upper, expected', [
    (4.99, 0.001, "candidate"),   # no SNR floor once nulls calibrate the SNR
    (None, 0.001, "none"),
    (float('nan'), None, "none"),
    (5.0, None, "pre-candidate"),
    (7.0, 0.005, "candidate"),
    (7.0, 0.01, "weak candidate"),
    (7.0, 0.049, "weak candidate"),
    (7.0, 0.05, "none"),
])
def test_decision_level(snr, fap_upper, expected):
    assert report.decision_level(snr, fap_upper) == expected


# --- data gaps and edges -------------------------------------------------------------------------------------------

def segmented_time():
    """Two segments, 0-10 d and 12-20 d, at 30-min cadence, with a 2-point (1 h) hole at 5 d."""
    time = np.concatenate([np.arange(0, 10, 1 / 48), np.arange(12, 20, 1 / 48)])
    return time[(time < 5.0) | (time > 5.05)]


def test_data_gaps_ignore_short_holes():
    gaps = report.data_gaps(segmented_time(), min_gap=0.25)
    assert len(gaps) == 1
    assert gaps[0][0] == pytest.approx(10 - 1 / 48) and gaps[0][1] == pytest.approx(12)


@pytest.mark.parametrize('moment, distance, kind', [
    (12.3, 0.3, "after a gap"),
    (9.5, 10 - 1 / 48 - 9.5, "before a gap"),
    (0.4, 0.4, "data start"),
    (19.5, 20 - 1 / 48 - 19.5, "data end"),
    (11.0, 0.0, "inside a gap"),
    (25.0, 0.0, "outside the data"),
])
def test_edge_distance(moment, distance, kind):
    found, found_kind, _ = report.edge_distance(moment, segmented_time(), min_gap=0.25)
    assert found == pytest.approx(distance)
    assert found_kind == kind


def test_short_hole_is_not_an_edge():
    distance, kind, _ = report.edge_distance(5.1, segmented_time(), min_gap=0.25)
    assert distance > 4 and kind == "before a gap"


def test_flux_step_across_a_gap():
    time = segmented_time()
    flux = np.where(time > 11, 1.0 + 500e-6, 1.0) + np.random.default_rng(1).normal(0, 50e-6, len(time))
    step, error = report.flux_step(time, flux, report.data_gaps(time)[0])
    assert step == pytest.approx(500e-6, abs=4 * error)
    assert error < 30e-6
    assert report.flux_step(time, flux, (30.0, 31.0)) == (None, None)


# --- moon signal inside the planet transit -------------------------------------------------------------------------

def test_in_transit_fraction():
    time = np.linspace(-1, 1, 2001)
    planet_mid, duration = 0.0, 0.2
    inside = np.where(np.abs(time) < 0.05, 1 - 1e-3, 1.0)
    outside = np.where(np.abs(time - 0.5) < 0.05, 1 - 1e-3, 1.0)
    half = np.where((np.abs(time) < 0.05) | (np.abs(time - 0.5) < 0.05), 1 - 1e-3, 1.0)
    assert report.in_transit_fraction(time, inside, [planet_mid], duration) == pytest.approx(1.0)
    assert report.in_transit_fraction(time, outside, [planet_mid], duration) == pytest.approx(0.0)
    assert report.in_transit_fraction(time, half, [planet_mid], duration) == pytest.approx(0.5, abs=0.02)
    assert report.in_transit_fraction(time, np.ones(len(time)), [planet_mid], duration) is None


def test_timing_scatter_and_empirical_fap():
    rms, precision, ratio = report.timing_scatter([1.0, -1.0, 1.0, -1.0, None], [0.5, 0.5, 0.5, 0.5, 0.5])
    assert (rms, precision, ratio) == (pytest.approx(1.0), 0.5, pytest.approx(2.0))
    assert report.timing_scatter([1.0], [0.5]) == (None, None, None)
    k, n, empirical, largest = report.empirical_false_alarm(5.0, [1.0, 2.0, 6.0, None, float('nan')])
    assert (k, n, largest) == (1, 3, 6.0)
    assert empirical == pytest.approx(2 / 4)


def fake_run(tmp_path, **kwargs):
    values = dict(object_dir=str(tmp_path), max_snr=8.0, loo_snr_min=2.0, single_event=True,
                  SINGLE_EVENT_SNR_FRACTION=0.5, bary_t0s=[0.0, 100.0], fap_upper=0.004, null_snrs=[1.0] * 20,
                  absorbed_fraction=1.58, planet_epoch_depths=[{"t0": 0.0, "depth_ppm": -118.0}],
                  planet_rp_over_rstar=0.03)
    values.update(kwargs)
    return SimpleNamespace(**values)


def test_flags_warn_on_the_known_artefacts(tmp_path):
    emls = fake_run(tmp_path)
    derived = {"epochs": [{"t0": 0.0, "snr": 8.5, "edge": 0.3, "edge_kind": "after a gap", "near_edge": True,
                           "step": 900e-6},
                          {"t0": 100.0, "snr": 0.5, "edge": 30.0, "edge_kind": "data end", "near_edge": False}],
               "in_transit_fraction": 0.9, "moon_depth": 300e-6, "planet_depth": 0.0009, "edge_limit": 1.0}
    flags = {row["name"]: row for row in report.compute_flags(emls, derived)}
    for name in ("Single event (LOO SNR / SNR)", "Epochs used", "Strongest epoch / total SNR",
                 "Moon dip near a data edge", "Flux step at gap / moon depth", "Moon signal in transit (T14)",
                 "Absorbed fraction", "Depth correction / planet depth"):
        assert flags[name]["status"] == "WARN", name
    assert flags["Depth correction / moon depth"]["status"] == "OK"  # 118 of 300 ppm
    # Quantities the fake run lacks give 'n/a' rows, never an exception.
    assert flags["Planet shape check"]["status"] == "n/a"
    assert flags["Red-noise factor beta"]["status"] == "n/a"


# --- guards --------------------------------------------------------------------------------------------------------

def test_a_failing_section_does_not_stop_the_pdf(tmp_path):
    def good(emls, derived):
        return [report._page("good", emls, derived)]

    def bad(emls, derived):
        raise RuntimeError("broken section")

    path = report.write_report(fake_run(tmp_path), sections=(("good", good), ("bad", bad), ("good again", good)))
    assert os.path.exists(path) and not os.path.exists(path + ".partial")
    assert pdf_pages(path) == 3


def test_failure_inside_the_report_does_not_propagate(tmp_path, monkeypatch, caplog):
    def explode(*args, **kwargs):
        raise SystemExit("a library exited")

    monkeypatch.setattr(report, "write_report", explode)
    with caplog.at_level(logging.ERROR):
        assert report.write_report_safely(fake_run(tmp_path)) is None
        assert ExoMoonLeastSquares.write_report(fake_run(tmp_path)) is None
    assert "could not be written" in caplog.text


def test_a_failed_pdf_never_leaves_a_partial_file(tmp_path, monkeypatch):
    def broken_savefig(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(report.PdfPages, "savefig", broken_savefig)
    assert report.write_report_safely(fake_run(tmp_path)) is None
    assert not os.path.exists(os.path.join(str(tmp_path), report.REPORT_NAME + ".partial"))


# --- one run -------------------------------------------------------------------------------------------------------

NULLS = list(np.linspace(2.0, 5.0, 40))


def small_run(output_dir, figures_off=False, **run_kwargs):
    t0s, time, flux, flux_err, duration = continuous_curve(3, epochs=4, moon_radius=3.0)
    # exposure_time explicit: the autouse fixture of conftest.py does not reach the module-scoped fixture.
    emls = guard.build(flux, time, flux_err, str(output_dir), t0s, duration, exposure_time=None,
                       **({"figures": False} if figures_off else {}))
    emls.run(null_snrs=NULLS, **run_kwargs)
    return emls


@pytest.fixture(scope='module')
def reported_run(tmp_path_factory):
    return small_run(tmp_path_factory.mktemp("report"), report=True)


def test_run_writes_the_report(reported_run):
    path = os.path.join(reported_run.object_dir, report.REPORT_NAME)
    assert reported_run.report_path == path and os.path.exists(path)
    # summary, moon parameters, folded transit, timing and noise, and the 4 epochs on one page; no section failed.
    assert pdf_pages(path) == 5
    assert not reported_run.report_derived.get("error")
    assert reported_run.report_derived["decision"] == "candidate"
    assert reported_run.keep_report_data is False


def test_the_report_does_not_change_the_search(reported_run, tmp_path):
    plain = small_run(tmp_path, report=False)
    assert not os.path.exists(os.path.join(str(tmp_path), report.REPORT_NAME))
    for name in ("max_snr", "fap", "fap_upper", "recovered_period", "recovered_alpha", "best_snr_radius",
                 "loo_snr_min", "absorbed_fraction", "red_noise_factor"):
        assert getattr(plain, name) == getattr(reported_run, name), name
    assert plain.recovered_t0s == reported_run.recovered_t0s


def test_fast_mode_draws_nothing_and_finds_the_same(reported_run, tmp_path):
    """figures=False: no figure or report file at all, whatever plot and report say, and the same results."""
    plain = small_run(tmp_path, plot=True, report=True, figures_off=True)
    written = [name for _, _, names in os.walk(str(tmp_path)) for name in names]
    assert not [name for name in written if name.endswith((".png", ".pdf"))]
    assert plain.report_path is None
    for name in ("max_snr", "fap", "fap_upper", "recovered_period", "recovered_alpha", "best_snr_radius",
                 "loo_snr_min", "absorbed_fraction", "red_noise_factor"):
        assert getattr(plain, name) == getattr(reported_run, name), name


def test_a_failing_section_inside_a_run(tmp_path, monkeypatch):
    def bad(emls, derived):
        raise ValueError("no data for this page")

    monkeypatch.setattr(report, "SECTIONS", (("summary", report.summary_page), ("bad", bad)))
    emls = small_run(tmp_path, report=True)
    assert np.isfinite(emls.max_snr)
    assert pdf_pages(emls.report_path) == 2


def test_report_errors_never_stop_a_run(tmp_path, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("report bug")

    monkeypatch.setattr(report, "write_report", explode)
    emls = small_run(tmp_path, report=True)
    assert emls.report_path is None and np.isfinite(emls.max_snr)


# --- planet-fit banner -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize('status, expected', [
    (None, None),
    ({"converged": True, "at_bound": []}, None),
    ({"converged": True, "at_bound": ["t14"]}, "STOPPED AT ITS BOUND IN T14"),
    ({"converged": False, "at_bound": []}, "DID NOT CONVERGE"),
])
def test_planet_fit_alert(tmp_path, status, expected):
    alert = report.planet_fit_alert(fake_run(tmp_path, fold_fit_status=status, planet_duration=0.355,
                                             catalog_planet_duration=0.6916))
    if expected is None:
        assert alert is None
    else:
        assert expected in alert and "T14 8.5 h fitted, 16.6 h input" in alert


def test_banner_on_every_page_moves_the_content_down(tmp_path):
    kept = []

    def section(emls, derived):
        fig = report._page("one", emls, derived)
        ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
        kept.append(ax)
        return [fig, report._page("two", emls, derived)]

    path = report.write_report(fake_run(tmp_path, fold_fit_status={"converged": True, "at_bound": ["t14"]}),
                               sections=(("s", section),))
    assert pdf_pages(path) == 2
    assert kept[0].get_position().y1 <= report.ALERT_SPACE + 1e-9
    flags = __import__('json').load(open(os.path.splitext(path)[0] + "_flags.json"))
    assert "STOPPED AT ITS BOUND" in flags["planet_fit_alert"]


def test_no_banner_for_a_clean_planet_fit(tmp_path):
    kept = []

    def section(emls, derived):
        fig = report._page("one", emls, derived)
        kept.append(fig.add_axes([0.1, 0.1, 0.8, 0.85]))
        return [fig]

    report.write_report(fake_run(tmp_path, fold_fit_status={"converged": True, "at_bound": []}),
                        sections=(("s", section),))
    assert kept[0].get_position().y1 == pytest.approx(0.95)
