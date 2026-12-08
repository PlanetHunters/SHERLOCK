"""
Tests of the calibrated MORIARTY search of a SHERLOCK results directory (``sherlockpipe.moriarty``).

The network and ``search_star`` are replaced (``MoriartySearch.score`` and ``MoriartySearch.search``) so that no model
is needed; the WATSON cards and the PDF are the real ones, offline.
"""
import os
import shutil
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from sherlockpipe import moriarty as moriarty_cli
from sherlockpipe.single_transits import report as report_module
from sherlockpipe.single_transits.run import run_moriarty
from sherlockpipe.single_transits.search import CARDS_FILE, EVENTS_FILE, SCORES_FILE, TRANSIT_MASKS_FILE, \
    MoriartySearch, known_transits_from_candidates, known_transits_from_masks, mandatory_verdict, report_file_name, \
    catalog_known_transits, known_event_mask, rules_coverage, run_transit_masks, signal_of_events, star_parameters, \
    watson_frame

OBJECT_ID = "TIC 1234"
EVENT_T0S = (1005.3, 1019.7)


def _object_dir(directory):
    """A small SHERLOCK results directory: 10-min cadence over two sectors with a gap, two box dips."""
    rng = np.random.default_rng(1)
    time = np.concatenate([np.arange(1000.0, 1012.0, 10 / 1440), np.arange(1014.0, 1026.0, 10 / 1440)])
    flux = 1 + rng.normal(0, 5e-4, len(time))
    for t0 in EVENT_T0S:
        flux[np.abs(time - t0) < 0.1] -= 3e-3
    sector = np.where(time < 1013, 1, 2)
    pd.DataFrame({"time": time, "flux": flux, "flux_err": 5e-4}).to_csv(directory / "lc_predetrends.csv", index=False)
    pd.DataFrame({"time": time, "flux": flux, "flux_err": 5e-4, "sector": sector}).to_csv(directory / "lc.csv",
                                                                                         index=False)
    pd.DataFrame({"time": time, "flux": flux * 5000, "flux_err": 2.5, "background_flux": 100 + rng.normal(0, 1, len(time)),
                  "quality": 0, "centroids_x": 100 + rng.normal(0, 0.01, len(time)),
                  "centroids_y": 200 + rng.normal(0, 0.01, len(time)), "motion_x": rng.normal(0, 0.01, len(time)),
                  "motion_y": rng.normal(0, 0.01, len(time))}).to_csv(directory / "lc_data.csv")
    pd.DataFrame([{"obj_id": OBJECT_ID, "ra": 10.0, "dec": -20.0, "R_star": 0.9, "R_star_lerr": 0.05,
                   "R_star_uerr": 0.06, "M_star": 0.95, "M_star_lerr": 0.04, "M_star_uerr": 0.05,
                   "Teff_star": 5500, "logg": 4.5, "v": 11.0, "j": 10.0, "h": 9.7, "k": 9.6}]).to_csv(
        directory / "params_star.csv", index=False)
    pd.DataFrame([{"curve": 1, "period": 3.3, "per_err": 1e-3, "duration": 120.0, "t0": 1001.1, "depth": 1.0,
                   "snr": 10, "Object Id": OBJECT_ID, "run": 1},
                  {"curve": 2, "period": 7.7, "per_err": 2e-3, "duration": 180.0, "t0": 1002.2, "depth": 1.0,
                   "snr": 9, "Object Id": OBJECT_ID, "run": 2}]).to_csv(directory / "candidates.csv", index=False)
    return directory


def _events():
    """Two events as search_star returns them: one passes every filter, one fails the S/N red."""
    from exoml.santo.single_transits import EVENT_COLUMNS
    rows = []
    for t0, snr in zip(EVENT_T0S, (12.0, 3.0)):
        row = {column: np.nan for column in EVENT_COLUMNS}
        row.update({"object_id": OBJECT_ID, "t0": t0, "duration_h": 4.8, "depth_ppt": 3.0, "depth_err_ppt": 0.2,
                    "snr_red": snr, "shape_dbic": 60.0, "max_score": 0.95, "cadence_s": 600.0,
                    "gap_distance_d": 3.0, "selection": "kept", "status": "candidate", "flags": "",
                    "pass_network": True, "pass_rules": True, "pass_snr_red": snr >= 5, "pass_shape": True,
                    "pass_gap": True, "pass_background": True, "network_threshold": 0.9})
        row["candidate"] = snr >= 5
        rows.append(row)
    return pd.DataFrame(rows)[list(EVENT_COLUMNS)]


@pytest.fixture
def fake_network():
    """MoriartySearch without the model: constant scores and the two events of :func:`_events`."""
    calls = {}

    def score(self, time, flux):
        return [np.asarray(time, dtype=float)], [np.full(len(time), 0.1)], "fake-model.keras"

    def search(self, time, flux, star, known_transits, lc_data, scores):
        calls.update(star=star, known=known_transits, lc_data=lc_data, min_score=self.min_score)
        return _events()
    with mock.patch.object(MoriartySearch, "score", score), mock.patch.object(MoriartySearch, "search", search):
        yield calls


# ---------------------------------------------------------------------------------------------- inputs
def test_known_transits_come_from_the_candidates_with_the_duration_in_days():
    candidates = pd.DataFrame([{"period": 3.3, "t0": 1001.1, "duration": 120.0, "per_err": 1e-3, "number": 2}])
    transit, = known_transits_from_candidates(candidates)
    assert transit.period == 3.3 and transit.epoch == 1001.1
    assert transit.duration == pytest.approx(120 / 1440)
    assert transit.period_err == pytest.approx(1e-3)
    assert transit.name == "SHERLOCK candidate 2"
    assert known_transits_from_candidates(None) == []


def test_star_parameters_take_the_largest_error_and_refuse_a_missing_mass():
    star = star_parameters(pd.DataFrame([{"R_star": 0.9, "R_star_lerr": 0.05, "R_star_uerr": 0.06, "M_star": 0.95,
                                          "M_star_lerr": 0.04, "M_star_uerr": 0.05}]))
    assert (star.radius, star.mass, star.radius_err, star.mass_err) == (0.9, 0.95, 0.06, 0.05)
    assert star_parameters(pd.DataFrame([{"R_star": 0.9, "M_star": np.nan}])) is None
    assert star_parameters(None) is None


def test_the_watson_frame_has_the_sectors_and_the_auxiliary_series(tmp_path):
    directory = _object_dir(tmp_path)
    frame = watson_frame(pd.read_csv(directory / "lc_predetrends.csv"), pd.read_csv(directory / "lc_data.csv"),
                         pd.read_csv(directory / "lc.csv"))
    assert {"time", "flux", "sector", "sap_flux", "sap_bkg", "centroid_x", "centroid_y", "motion_x",
            "motion_y"} <= set(frame.columns)
    assert frame["sector"].notna().all() and frame["sap_bkg"].notna().all()


def test_the_verdict_without_cards_comes_from_the_mandatory_filters():
    events = _events()
    assert mandatory_verdict(events.iloc[0]) == "green"
    assert mandatory_verdict(events.iloc[1]) == "red"
    assert mandatory_verdict({**events.iloc[0].to_dict(), "pass_network": False}) == "amber"


# ---------------------------------------------------------------------------------------------- the run
@pytest.mark.integration
def test_the_run_writes_the_events_the_scores_the_cards_and_the_report(tmp_path, fake_network):
    directory = _object_dir(tmp_path)
    events = run_moriarty(str(directory), [], online=False)
    output = directory / "moriarty"
    assert {EVENTS_FILE, SCORES_FILE, CARDS_FILE, report_file_name(OBJECT_ID)} <= set(os.listdir(output))
    assert (directory / "moriarty.log").exists()
    assert len(events) == 2 and fake_network["known"] == [] and fake_network["min_score"] == 0.5
    assert fake_network["star"].radius == 0.9 and "background_flux" in fake_network["lc_data"]
    cards = pd.read_csv(output / CARDS_FILE)
    # every event has a card row and a page of its own, red events included, in the order of the table
    assert sorted(cards["t0"]) == sorted(EVENT_T0S)
    assert cards["verdict"].iloc[0] == "red"
    assert cards["page"].notna().all() and list(cards["page"]) == sorted(cards["page"])
    with open(output / report_file_name(OBJECT_ID), "rb") as f:
        assert f.read(5) == b"%PDF-"


@pytest.mark.integration
def test_the_report_is_written_when_watson_fails(tmp_path, fake_network):
    directory = _object_dir(tmp_path)
    with mock.patch("watson.single_transit_vetting.prepare_report", side_effect=RuntimeError("no cards")):
        run_moriarty(str(directory), [], online=False)
    output = directory / "moriarty"
    names = set(os.listdir(output))
    assert {EVENTS_FILE, SCORES_FILE, report_file_name(OBJECT_ID)} <= names
    assert CARDS_FILE not in names


def test_a_failing_report_never_stops_the_run(tmp_path, fake_network):
    directory = _object_dir(tmp_path)
    with mock.patch.object(report_module.MoriartyReport, "create", side_effect=RuntimeError("broken")):
        events = run_moriarty(str(directory), [], online=False)
    assert len(events) == 2
    assert {EVENTS_FILE, SCORES_FILE} <= set(os.listdir(directory / "moriarty"))
    assert report_file_name(OBJECT_ID) not in os.listdir(directory / "moriarty")


def test_masked_candidates_are_known_transits_and_name_the_directory(tmp_path, fake_network):
    directory = _object_dir(tmp_path)
    with mock.patch.object(report_module, "write_moriarty_report", return_value=None):
        run_moriarty(str(directory), [0, 1], online=False)
    assert [t.name for t in fake_network["known"]] == ["SHERLOCK candidate 1", "SHERLOCK candidate 2"]
    assert fake_network["known"][1].duration == pytest.approx(180 / 1440)
    assert os.path.isdir(directory / "moriarty_1,2")


def test_the_transits_masked_by_the_run_are_known_transits(tmp_path, fake_network):
    directory = _object_dir(tmp_path)
    pd.DataFrame([{"source": "INITIAL_TRANSIT_MASK", "name": "user mask 1", "P": 4.4, "T0": 1003.0, "D": 90.0},
                  {"source": "INITIAL_OIS_MASK", "name": "OI 101.01", "P": 6.6, "T0": 1004.0, "D": 240.0}]).to_csv(
        directory / TRANSIT_MASKS_FILE, index=False)
    with mock.patch.object(report_module, "write_moriarty_report", return_value=None):
        run_moriarty(str(directory), [0], online=False)
    assert [t.name for t in fake_network["known"]] == ["SHERLOCK candidate 1", "user mask 1 (masked by the run)",
                                                       "OI 101.01 (masked by the run)"]
    assert fake_network["known"][2].duration == pytest.approx(240 / 1440)


def test_older_runs_take_the_transit_masks_of_their_properties(tmp_path):
    (tmp_path / "properties.yaml").write_text(
        "INITIAL_TRANSIT_MASK:\n  - {P: 1.0, T0: 1000.0, D: 60}\n"
        "TARGETS:\n  'TIC 1234':\n    INITIAL_TRANSIT_MASK:\n      - {P: 2.5, T0: 1001.5, D: 120}\n")
    known = run_transit_masks(str(tmp_path), "TIC 1234")
    assert [(t.period, t.epoch) for t in known] == [(2.5, 1001.5)]
    assert [t.period for t in run_transit_masks(str(tmp_path), "TIC 999")] == [1.0]
    assert run_transit_masks(str(tmp_path / "missing"), "TIC 1234") == []
    assert known_transits_from_masks([{"P": "nan", "T0": 1.0, "D": 60}, {"P": 1.0}]) == []


def test_the_rules_coverage_drops_around_known_transits_removed_or_not():
    from exoml.santo.single_transits import KnownTransit
    from exoml.santo.single_transits.ephemerides import known_transits_mask
    time = np.arange(1000.0, 1020.0, 2 / 1440)
    planet = [KnownTransit(epoch=1000.5, period=1.5, duration=1.5 / 24, name="b")]
    alone = rules_coverage(time, durations_h=(2.0,), samples=400)
    masked = rules_coverage(time, planet, durations_h=(2.0,), samples=400)
    removed = time[~known_transits_mask(time, planet, duration_factor=0.5)]
    assert alone[2.0] > 0.95
    assert masked[2.0] < alone[2.0] - 0.2
    # the cadences of the planet removed from the light curve (as lcbuilder does) and passed as known: same coverage
    assert rules_coverage(removed, planet, durations_h=(2.0,), samples=400)[2.0] == pytest.approx(masked[2.0], abs=0.03)
    assert rules_coverage(time[:3]) is None


def test_the_run_writes_the_masks_it_removed(tmp_path):
    from sherlockpipe.search.sherlock import Sherlock

    class Info:
        initial_transit_mask = [{"P": 2.0, "T0": 1000.0, "D": 60}]

    class Build:
        ois_transit_masks = [{"P": 3.0, "T0": 1001.0, "D": 120, "name": "OI 5.01"}]
    Sherlock._Sherlock__write_transit_masks(str(tmp_path), Info(), Build())
    table = pd.read_csv(tmp_path / TRANSIT_MASKS_FILE)
    assert list(table["source"]) == ["INITIAL_TRANSIT_MASK", "INITIAL_OIS_MASK"]
    assert list(table["name"]) == ["user mask 1", "OI 5.01"]
    Info.initial_transit_mask = None
    Sherlock._Sherlock__write_transit_masks(str(tmp_path), Info(), object())
    assert TRANSIT_MASKS_FILE not in os.listdir(tmp_path)


def test_the_report_takes_the_target_pixel_files_of_the_run(tmp_path, fake_network):
    directory = _object_dir(tmp_path)
    (directory / "tpfs").mkdir()
    with mock.patch.object(report_module, "write_moriarty_report", return_value=None) as write:
        run_moriarty(str(directory), [], online=False)
    assert write.call_args.kwargs["pixels"] == {OBJECT_ID: [str(directory / "tpfs")]}
    assert set(write.call_args.kwargs["settings"]["coverage"]) == {1.0, 2.0, 4.0}


def _catalogues(directory):
    """Small TOI, CTOI and KOI tables with the columns of SHERLOCK's OisManager files."""
    pd.DataFrame([{"Object Id": "TIC 1234", "OI": "TOI 9.01", "Epoch (BJD)": 2458001.5, "Epoch (BJD) err": 0.001,
                   "Period (days)": 3.0, "Period (days) err": 1e-4, "Duration (hours)": 2.0, "Disposition": "PC"},
                  {"Object Id": "TIC 1234", "OI": "TOI 9.02", "Epoch (BJD)": 2458005.25, "Period (days)": np.nan,
                   "Duration (hours)": 3.0, "Disposition": "PC"},
                  {"Object Id": "TIC 1234", "OI": "TOI 9.03", "Epoch (BJD)": np.nan, "Period (days)": 2.0,
                   "Duration (hours)": 1.0},
                  {"Object Id": "TIC 999", "OI": "TOI 1.01", "Epoch (BJD)": 2458001.0, "Period (days)": 1.0,
                   "Duration (hours)": 1.0}]).to_csv(directory / "tois.csv", index=False)
    pd.DataFrame([{"Object Id": "TIC 1234", "OI": "CTOI 1234.01", "Transit Epoch (BJD)": 2458002.0,
                   "Period (days)": 5.0, "Duration (hours)": 2.5},
                  {"Object Id": "TIC 1234", "OI": "CTOI 1234.02", "Transit Epoch (BJD)": 24580020.0,
                   "Period (days)": 5.0, "Duration (hours)": 2.5}]).to_csv(directory / "ctois.csv", index=False)
    pd.DataFrame([{"Object Id": "KIC 77", "OI": "K00077.01", "Epoch (BJD)": 2454953.5, "Period (days)": 10.0,
                   "Duration (hours)": 4.0, "Disposition": "CONFIRMED"}]).to_csv(directory / "kois.csv", index=False)
    return directory


def test_the_catalogues_give_the_known_transits_of_the_target_in_mission_time(tmp_path):
    directory = _catalogues(tmp_path)
    known = catalog_known_transits("TIC 1234", str(directory))
    assert [t.name for t in known] == ["TOI 9.01 (PC, catalogue)", "TOI 9.02 (PC, catalogue)",
                                       "CTOI 1234.01 (catalogue)"]
    assert known[0].epoch == pytest.approx(1001.5) and known[0].period_err == pytest.approx(1e-4)
    assert np.isnan(known[1].period) and known[2].epoch == pytest.approx(1002.0)
    kepler = catalog_known_transits("KIC 77", str(directory))
    assert kepler[0].epoch == pytest.approx(2454953.5 - 2454833.0)          # BKJD, not BTJD
    assert catalog_known_transits("TIC 1234", str(tmp_path / "missing")) == []
    assert catalog_known_transits("Gaia 1", str(directory)) == []


def test_events_at_known_transits_are_listed_apart(tmp_path, fake_network):
    directory = _object_dir(tmp_path)
    (tmp_path / "catalogues").mkdir()
    catalogues = _catalogues(tmp_path / "catalogues")
    # TOI 9.02 (single, 1005.25 BTJD, 3 h) sits 0.05 d from the first event: the event is at a known transit
    with mock.patch.object(report_module, "write_moriarty_report", return_value=None) as write, \
            mock.patch("sherlockpipe.single_transits.search.catalog_known_transits",
                       side_effect=lambda object_id, directory=None: catalog_known_transits(object_id, str(catalogues))):
        events = run_moriarty(str(directory), [], online=False)
    assert len(events) == 2 and "TOI 9.02 (PC, catalogue)" in [t.name for t in fake_network["known"]]
    kwargs = write.call_args.kwargs
    assert list(kwargs["known_events"]["t0"]) == [EVENT_T0S[0]]
    assert list(write.call_args.args[2]["t0"]) == [EVENT_T0S[1]]
    with mock.patch.object(report_module, "write_moriarty_report", return_value=None):
        run_moriarty(str(directory), [], online=False, catalog_mask=False)
    assert fake_network["known"] == []
    assert not known_event_mask(pd.DataFrame({"t0": [1.0]}), []).any()


def test_the_signals_of_the_run_name_their_events_without_being_masked(tmp_path, fake_network):
    directory = _object_dir(tmp_path)
    candidates = pd.read_csv(directory / "candidates.csv")
    candidates.loc[1, "t0"] = EVENT_T0S[0] - 2 * 7.7          # signal 2 has a transit at the first event
    candidates.to_csv(directory / "candidates.csv", index=False)
    with mock.patch.object(report_module, "write_moriarty_report", return_value=None) as write:
        events = run_moriarty(str(directory), [], online=False, catalog_mask=False)
    # nothing is masked: the search gets no known transit, so the light curve keeps the transits of the signals
    assert fake_network["known"] == []
    assert events["sherlock_signal"].iloc[0] == 2 and np.isnan(events["sherlock_signal"].iloc[1])
    saved = pd.read_csv(directory / "moriarty" / EVENTS_FILE)
    assert saved["sherlock_signal"].iloc[0] == 2
    kwargs = write.call_args.kwargs
    assert list(kwargs["known_events"]["t0"]) == [EVENT_T0S[0]]
    assert list(write.call_args.args[2]["t0"]) == [EVENT_T0S[1]]
    assert [t.name for t in kwargs["known_transits"]] == ["SHERLOCK signal 1 (not masked)",
                                                          "SHERLOCK signal 2 (not masked)"]


def test_a_masked_signal_is_not_named_twice(tmp_path, fake_network):
    directory = _object_dir(tmp_path)
    with mock.patch.object(report_module, "write_moriarty_report", return_value=None) as write:
        run_moriarty(str(directory), [0], online=False, catalog_mask=False)
    assert [t.name for t in fake_network["known"]] == ["SHERLOCK candidate 1"]
    assert [t.name for t in write.call_args.kwargs["known_transits"]] == ["SHERLOCK candidate 1",
                                                                         "SHERLOCK signal 2 (not masked)"]


def test_signal_of_events_without_signals_or_events():
    from exoml.santo.single_transits import KnownTransit
    assert len(signal_of_events(pd.DataFrame({"t0": []}), [], [])) == 0
    assert np.isnan(signal_of_events(pd.DataFrame({"t0": [1.0]}), [], [])).all()
    signal = KnownTransit(epoch=10.0, period=5.0, duration=0.1, name="SHERLOCK signal 3 (not masked)")
    assert list(signal_of_events(pd.DataFrame({"t0": [20.02, 22.5]}), [signal], [3]))[0] == 3
    assert np.isnan(signal_of_events(pd.DataFrame({"t0": [22.5]}), [signal], [3])).all()


def test_the_report_lists_the_known_transits_and_their_events(tmp_path):
    from exoml.santo.single_transits import KnownTransit
    events = _events()
    known = [KnownTransit(epoch=1005.3, period=np.nan, duration=0.2, name="TOI 9.02 (PC, catalogue)"),
             KnownTransit(epoch=1001.1, period=3.3, duration=0.08, name="user mask 1 (masked by the run)")]
    frame = watson_frame(pd.read_csv(_object_dir(tmp_path) / "lc_predetrends.csv"))
    report = report_module.MoriartyReport(str(tmp_path), OBJECT_ID, events.iloc[[1]], frame, known_transits=known,
                                          known_events=events.iloc[[0]], online=False)
    rows = report._known_rows()
    assert rows[1][0].startswith("TOI 9.02") and rows[1][2:4] == ["1", "1"]
    assert rows[2][3] == "0"


def test_a_failed_search_keeps_the_previous_results(tmp_path):
    directory = _object_dir(tmp_path)
    (directory / "moriarty").mkdir()
    (directory / "moriarty" / EVENTS_FILE).write_text("old")
    with mock.patch.object(MoriartySearch, "score", side_effect=FileNotFoundError("no model")):
        with pytest.raises(FileNotFoundError):
            run_moriarty(str(directory), [], online=False)
    assert (directory / "moriarty" / EVENTS_FILE).read_text() == "old"


# ---------------------------------------------------------------------------------------------- command line
def test_the_command_line_options():
    args = moriarty_cli.build_parser().parse_args([])
    assert (args.min_score, args.lc_file, args.cpus, args.offline, args.model, args.mask_candidate) == \
        (0.5, "lc_predetrends.csv", 1, False, None, "")
    assert moriarty_cli.build_parser().parse_args(["--threshold", "0.7"]).min_score == 0.7
    assert moriarty_cli.parse_mask_candidates("1,3") == [0, 2]
    assert moriarty_cli.parse_mask_candidates("") == []


def test_the_command_passes_its_options_to_the_run():
    with mock.patch("sherlockpipe.single_transits.run.run_moriarty", autospec=True) as run:
        moriarty_cli.main(["--object_dir", "/data/x", "--mask_candidate", "2", "--min_score", "0.6", "--cpus", "3",
                           "--offline", "--model", "/m.keras", "--disable_snr_projected"])
    run.assert_called_once_with("/data/x", [1], min_score=0.6, lc_file="lc_predetrends.csv", workers=3,
                                online=False, model_path="/m.keras", batch_size=1024, catalog_mask=True)


def test_the_candidates_option_and_the_catalogue_switch():
    with mock.patch("sherlockpipe.single_transits.run.run_moriarty", autospec=True) as run:
        moriarty_cli.main(["--candidates", "1,2,3", "--no_catalog_mask"])
    assert run.call_args.args[1] == [0, 1, 2] and run.call_args.kwargs["catalog_mask"] is False


# ---------------------------------------------------------------------------------------------- the real chain
def _model_available():
    try:
        from exoml.santo.single_transits import moriarty_model_path
        path = os.environ.get("EXOML_MORIARTY_MODEL") or os.path.join(
            os.path.expanduser("~"), ".exoml", "models", "moriarty-model-1", "SANTO_finetuned.keras")
        return os.path.exists(path)
    except Exception:
        return False


ENDPOINTS_DATA = os.path.join(os.path.dirname(__file__), "..", "..", "regression_tests", "test_endpoints_data")


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(not _model_available(), reason="MORIARTY model not available (set EXOML_MORIARTY_MODEL)")
@pytest.mark.skipif(not os.path.exists(os.path.join(ENDPOINTS_DATA, "lc_0.csv")), reason="stored light curve missing")
def test_the_real_chain_on_a_stored_light_curve(tmp_path):
    directory = tmp_path / "TIC368287008_all"
    directory.mkdir()
    for name in ("lc_0.csv", "lc.csv", "lc_data.csv", "params_star.csv", "candidates.csv"):
        shutil.copy(os.path.join(ENDPOINTS_DATA, name), directory / name)
    # the catalogue of this machine is not part of the test: TOI-2015.01 would take every event of this light curve
    events = run_moriarty(str(directory), [0], lc_file="lc_0.csv", online=False, catalog_mask=False)
    output = directory / "moriarty_1"
    names = set(os.listdir(output))
    assert {EVENTS_FILE, SCORES_FILE, CARDS_FILE, report_file_name("TIC 368287008")} <= names
    assert (events["max_score"] >= 0.5).all()
    scores = pd.read_csv(output / SCORES_FILE)
    assert scores["score"].between(0, 1).all() and len(scores) > 1000
