"""
The fits of SHERLOCK use the analytic transit model of alexfitter (``only_planets``), and the step that cannot (TTVs) turns it off.
"""
import os
import re

import pytest

import sherlockpipe
from sherlockpipe import ttvs

TEMPLATE = os.path.join(os.path.dirname(sherlockpipe.__file__), "resources", "allesfitter", "settings2.csv")


def settings_of(text):
    return {row.split(",")[0]: row.split(",")[1] for row in text.splitlines() if row and not row.startswith("#") and "," in row}


def test_the_fit_template_asks_for_the_analytic_model():
    settings = settings_of(open(TEMPLATE).read())
    assert settings["only_planets"] == "True"


def test_what_the_template_asks_for_is_what_the_analytic_model_accepts():
    """The settings that alexfitter refuses with only_planets (alexfitter/fast_model.py) are not in the template."""
    settings = settings_of(open(TEMPLATE).read())
    assert settings["phase_curve"] == "False"
    assert settings["host_shape_lc"] == "sphere"
    assert settings["host_ld_law_lc"] in ("quad", "lin")
    assert settings["fit_ttvs"] == "${sherlock:fit_ttvs}"           # filled with False by Fitter.overwrite_settings
    assert settings.get("N_flares", "") in ("", "0")                 # empty is no flares for alexfitter
    assert settings.get("phase_curve_style", "") in ("", "None")


def test_the_ttv_fit_goes_back_to_ellc(tmp_path, monkeypatch):
    text = open(TEMPLATE).read().replace("${sherlock:fit_ttvs}", "False").replace("${sherlock:gpu}", "True")
    (tmp_path / "settings.csv").write_text(text)
    monkeypatch.setattr(ttvs, "ttvs_dir", str(tmp_path), raising=False)
    ttvs.TtvFitter(True, 0.1, str(tmp_path), str(tmp_path))._tune_settings()
    settings = settings_of((tmp_path / "settings.csv").read_text())
    assert settings["fit_ttvs"] == "True" and settings["only_planets"] == "False"
    assert len(re.findall(r"^only_planets,", (tmp_path / "settings.csv").read_text(), flags=re.M)) == 1
    assert settings["gpu"] == "False"
