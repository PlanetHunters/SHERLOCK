"""Moon-parameter page of the report (`sherlockpipe.exomoon.parameter_figure`), 2026-11-27.

It draws the run's own best_period, best_alpha, best_tau, best_radius, epoch offsets, alias family and tidal
limits; it can be redrawn from emls_results.json alone, and a missing value or a failing panel never loses it.
"""
import json
import os

import numpy as np
import pytest

from sherlockpipe.exomoon import parameter_figure as pf
from sherlockpipe.tests.exomoon.test_report import reported_run, small_run  # noqa: F401 (module fixture)


def test_values_come_from_the_run(reported_run):
    values = pf.moon_parameter_values(reported_run)
    moon, planet = values["moon"], values["planet"]
    assert moon["period"] == reported_run.recovered_period and moon["alpha"] == reported_run.recovered_alpha
    assert moon["tau"] == reported_run.best_tau and moon["radius"] == reported_run.best_snr_radius
    assert moon["semimajor_axis"] == pytest.approx(reported_run.best_tau * reported_run.planet_speed())
    assert planet["speed"] == pytest.approx(reported_run.planet_speed())
    assert len(values["offsets"]) == len(values["epochs"]) == len(reported_run.bary_t0s)
    assert np.all(np.abs(values["offsets"]) <= moon["tau"] + 1e-9)
    assert values["aliases"] and values["aliases"][0]["period"] == pytest.approx(reported_run.aliases[0]["period"])
    json.dumps(values, allow_nan=False)


def test_the_page_redraws_from_the_results_file(reported_run, tmp_path):
    values = pf.moon_parameter_values(reported_run)
    results = tmp_path / "emls_results.json"
    results.write_text(json.dumps({"moon_parameters": values}))
    out = pf.plot_moon_parameters(str(results), str(tmp_path / "moon.png"))
    assert os.path.getsize(out) > 10000


def test_missing_values_and_a_failing_panel_keep_the_page(reported_run, monkeypatch):
    values = pf.moon_parameter_values(reported_run)
    empty = {"planet": values["planet"], "moon": {k: None for k in values["moon"]}, "epochs": [], "offsets": None,
             "aliases": [], "tidal": {}, "max_snr": None}
    assert len(pf.moon_parameters_figure(empty).axes) == 6

    def broken(ax, values):
        raise RuntimeError("boom")
    monkeypatch.setattr(pf, "PANELS", (broken,) + pf.PANELS[1:])
    assert len(pf.moon_parameters_figure(values).axes) == 6
