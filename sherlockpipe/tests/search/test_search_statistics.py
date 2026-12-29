"""Regression tests for search statistics, scoring selectors, and OI matching (offline)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from lcbuilder.helper import LcbuilderHelper
from lcbuilder.star.starinfo import StarInfo

from sherlockpipe.ois.OisManager import OisManager
from sherlockpipe.scoring.AverageSpectrumSignalSelector import AverageSpectrumSignalSelector
from sherlockpipe.scoring.QuorumSnrBorderCorrectedSignalSelector import QuorumSnrBorderCorrectedSignalSelector
from sherlockpipe.search.BlsSearcher import BlsSearcher
from sherlockpipe.search.TlsSearcher import TlsSearcher
from sherlockpipe.search.sherlock import Flattener, Sherlock

STAR = StarInfo("x", (0.48, 0.19), 5772, 1, 4.4, 0.1, 1.0, 0.05, 0.05, 1.0, 0.05, 0.05)
PERIOD = 5.3


def light_curve(starts, noise=5e-4, depth=3e-3):
    rng = np.random.default_rng(1)
    time = np.concatenate([np.arange(start, start + 27, 30 / 1440) for start in starts])
    in_transit = np.abs((time - 1501 + PERIOD / 2) % PERIOD - PERIOD / 2) < 0.08
    return time, 1 - depth * in_transit + rng.normal(0, noise, time.size)


def target(**kwargs):
    return SimpleNamespace(
        **{
            **dict(
                fit_method="default",
                period_min=0.5,
                period_max=20.0,
                t0_fit_margin=0.05,
                cpu_cores=1,
                oversampling=3,
                duration_grid_step=1.1,
                search_engine="cpu",
                snr_min=5,
                sde_min=5,
                custom_transit_template=None,
            ),
            **kwargs,
        }
    )


def search(time, flux, grid, searcher=TlsSearcher):
    return searcher().search(target(), time, flux, STAR, 2, None, None, 1800, grid, None)


def test_quorum_snr_accepts_a_clear_signal():
    results = {
        i: SimpleNamespace(snr=30.0, sde=20.0, fap=0, border_score=1.0, period=3.0, t0=1500.0)
        for i in range(3)
    }
    selection = QuorumSnrBorderCorrectedSignalSelector(1.2, 0.25).select(
        1, target(), None, 2, None, None, results, None, 120
    )
    assert selection.score == 1


def test_depth_err_does_not_depend_on_the_length_of_the_gap():
    grid = np.linspace(PERIOD * 0.999, PERIOD * 1.001, 201)
    results = [search(*light_curve(starts), grid) for starts in ([1500, 1528], [1500, 1500 + 137 * PERIOD])]
    assert results[1].depth_err == pytest.approx(results[0].depth_err, rel=0.4)


def test_min_transits_count_is_passed_to_period_grid(tmp_path, monkeypatch):
    sherlock = Sherlock.__new__(Sherlock)
    sherlock.results_dir = str(tmp_path) + "/"
    sherlock.report = {}
    sherlock.ois = None
    sherlock.use_ois = False
    sherlock._Sherlock__fov_jobs = {}

    time = np.arange(1500, 1527, 30 / 1440)
    flux = np.ones_like(time)
    lc_build = SimpleNamespace(
        lc=SimpleNamespace(
            time=SimpleNamespace(value=time),
            flux=SimpleNamespace(value=flux),
            flux_err=SimpleNamespace(value=np.full_like(time, 5e-4)),
        ),
        lc_data=None,
        star_info=STAR,
        transits_min_count=None,
        cadence=1800,
    )
    sherlock_target = target(
        object_info=SimpleNamespace(sherlock_id=lambda: "TIC_1", mission_id=lambda: "TIC 1"),
        min_transits_count=4,
        compute_phase_coverage=False,
    )

    captured = {}

    class StopAfterGrid(BaseException):
        pass

    def spy_grid(t, pmin, pmax, oversampling, star_info, n_transits_min):
        captured["n_transits_min"] = n_transits_min
        raise StopAfterGrid()

    monkeypatch.setattr(sherlock, "_Sherlock__prepare", lambda st: lc_build)
    monkeypatch.setattr(sherlock, "_Sherlock__init_object_dir", lambda sid: str(tmp_path))
    monkeypatch.setattr(sherlock, "_Sherlock__write_transit_masks", lambda *a, **k: None)
    monkeypatch.setattr(sherlock, "_Sherlock__min_transits_count", lambda lcb, st: st.min_transits_count)
    monkeypatch.setattr(LcbuilderHelper, "calculate_period_grid", staticmethod(spy_grid))

    with pytest.raises(StopAfterGrid):
        sherlock._Sherlock__run_object(sherlock_target)
    assert captured["n_transits_min"] == 4


@pytest.mark.parametrize("shift", (-0.005, 0.005))
@pytest.mark.parametrize("epoch_column", ("Epoch (BJD)", "Transit Epoch (BJD)"))
def test_matching_oi(shift, epoch_column):
    sherlock = Sherlock.__new__(Sherlock)
    oi = {"Object Id": "TIC 1", "OI": "OI 1", "Epoch (BJD)": np.nan, "Transit Epoch (BJD)": np.nan, "Period (days)": 4.2}
    sherlock.ois = pd.DataFrame([{**oi, epoch_column: 2459001.0}])
    epoch = 2001.0 + 7 * 4.2 + shift
    assert sherlock._Sherlock__find_matching_oi(SimpleNamespace(mission_id=lambda: "TIC 1"), 4.2, epoch) == "OI 1"


def test_k2_objects_of_interest(tmp_path, monkeypatch):
    row = dict(epic_hostname="EPIC 1", pl_name="EPIC 1.01", disposition="CANDIDATE", pl_trandep=0.075, ra=1.0, dec=1.0)
    manager = OisManager(str(tmp_path))
    monkeypatch.setattr(manager, "_download", lambda url, columns: (None, pd.DataFrame([row])))
    manager.update_epic_csvs()
    ois = pd.read_csv(manager.epic_csv)
    assert ois["Object Id"][0] == "EPIC 1"
    assert ois["Depth (ppm)"][0] == pytest.approx(750.0)


def test_no_transit_fit_does_not_crash():
    time = np.arange(1500, 1527, 30 / 1440)
    flux = 1 + np.random.default_rng(0).normal(0, 3e-6, time.size)
    assert np.isnan(search(time, flux, np.linspace(1, 12, 200)).depth)


def test_average_spectrum_refines_single_period_and_sets_fap_and_per_err():
    time, flux = light_curve([1500, 1528])
    grid = np.linspace(3.5, 7.5, 250)
    r0 = search(time, flux, grid)
    r1 = search(time, flux, grid)
    captured_grids = []
    real_searcher = TlsSearcher()

    class SpySearcher:
        def search(self, sherlock_target, t, lc, star_info, n_min, run_res, rep, cadence, pgrid, dsp):
            captured_grids.append(list(pgrid))
            return real_searcher.search(sherlock_target, t, lc, star_info, n_min, run_res, rep, cadence, pgrid, dsp)

    st = target(searchers={"default": SpySearcher()})
    selection = AverageSpectrumSignalSelector().select(
        1, st, STAR, 2, time, {0: flux, 1: flux}, {0: r0, 1: r1}, [0.5, 0.7], 1800
    )
    assert len(captured_grids) == 1
    assert len(captured_grids[0]) == 1
    assert selection.transit_result.sde > 7.0
    assert np.isfinite(selection.transit_result.fap)
    assert selection.transit_result.fap == selection.transit_result.results.FAP
    assert selection.transit_result.per_err == selection.transit_result.results.period_uncertainty
    assert np.isfinite(selection.transit_result.per_err)


def test_bls_after_a_masked_run():
    time, flux = light_curve([1500])
    flux[(time > 1501) & (time < 1501.1)] = np.nan
    result = search(time, flux, np.linspace(5, 6, 300), BlsSearcher)
    assert result.snr > 5
    assert result.results.rp_rs == pytest.approx(np.sqrt(3e-3), rel=0.2)


def test_detrend_window_grid_matches_detrends_number(monkeypatch):
    sherlock = Sherlock.__new__(Sherlock)
    sherlock.wl_min = {STAR.object_id: 0.3}
    sherlock.wl_max = {STAR.object_id: 1.4}
    time = np.arange(1500, 1527, 30 / 1440)
    flux = np.ones_like(time)
    st = target(detrends_number=7, detrend_cores=1, detrend_method="biweight", bin_minutes=10)
    monkeypatch.setattr(Flattener, "flatten_bw", lambda self, fi: (flux, flux, time[:2], np.ones(2), 0.5))
    monkeypatch.setattr(sherlock, "_Sherlock__plot_detrends", lambda *a, **k: None)
    lcs, wl = sherlock._Sherlock__detrend(st, time, flux, np.full_like(time, 5e-4), STAR)
    assert len(wl) == 7
    assert lcs.shape[0] == 7
