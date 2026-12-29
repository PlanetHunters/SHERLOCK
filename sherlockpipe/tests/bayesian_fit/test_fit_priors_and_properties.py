"""Regression tests for Bayesian fit priors, detrend='no', and --properties loading (offline)."""
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from sherlockpipe import tidal
from sherlockpipe.bayesian_fit import run as fit_run
from sherlockpipe.bayesian_fit.fitter import Fitter
from sherlockpipe.vetting import run as vet_run


@pytest.mark.parametrize("fit_orbit", (False, True))
@pytest.mark.parametrize("period", (1.0, 3.0, 30.0))
def test_cosi_prior_covers_every_transiting_orbit(period, fit_orbit):
    star = pd.DataFrame([dict(R_star=1.0, R_star_lerr=0.05, R_star_uerr=0.05, M_star=1.0, M_star_lerr=0.05, M_star_uerr=0.05)])
    candidate = pd.Series(dict(name="SOI_1", t0=1500.0, period=period, per_err=0.001, rp_rs=0.1, depth=10.0, duration=120.0))
    params = Fitter.fill_candidate_params(candidate, star, fit_orbit)
    cosi_max = float(params.split("_cosi,")[1].split("uniform 0.0 ")[1].split(",")[0])
    min_required = 1.1 / (4.208 * period ** (2 / 3))
    assert cosi_max >= min_required
    assert cosi_max <= 1.0
    if fit_orbit and period <= 3.0:
        assert cosi_max >= min(1.0, 2 * min_required)


def test_fit_properties_loads_without_dataframe_append_and_infers_a(tmp_path, monkeypatch):
    pd.DataFrame([dict(obj_id="TIC 1", R_star=1.0, M_star=1.0, ld_a=0.4, ld_b=0.2)]).to_csv(
        tmp_path / "params_star.csv", index=False
    )
    pd.DataFrame([dict(period=3.5, t0=1501.0)]).to_csv(tmp_path / "candidates.csv", index=False)
    props = tmp_path / "fit.yaml"
    props.write_text(
        yaml.safe_dump(
            {
                "planets": [
                    {"period": 3.5, "t0": 1501.0, "duration": 120.0, "rp_rs": 0.05, "name": "SOI_1", "lc": "lc_0.csv"}
                ],
                "star": {"M_star": 1.0},
                "number": 1,
                "curve": 0,
            }
        )
    )
    captured = {}

    class StopAfterLoad(Exception):
        pass

    class FakeFitter:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, candidate_df, only_fit_candidate_df, star_df, *args, **kwargs):
            captured["candidate_df"] = candidate_df.copy()
            captured["star_df"] = star_df.copy()
            raise StopAfterLoad()

    monkeypatch.setattr(fit_run, "Fitter", FakeFitter)
    args = SimpleNamespace(
        object_dir=str(tmp_path),
        candidate=None,
        properties=str(props),
        only_initial=False,
        mcmc=False,
        detrend="no",
        fit_orbit=False,
        cpus=1,
        tolerance=0.01,
        odd_even=False,
        only_fit_candidate=None,
        rho_err_multi=1,
        sigma_err_multi=1,
        yerr_err_multi=1,
        odd_even_tolerance=None,
        gpu=False,
    )
    with pytest.raises(StopAfterLoad):
        fit_run.run_fit(args)
    assert captured["candidate_df"].iloc[0]["a"] == pytest.approx(0.0451, rel=0.05)
    assert captured["candidate_df"].iloc[0]["name"] == "SOI_1"


def test_vet_properties_loads_without_dataframe_append(tmp_path, monkeypatch):
    pd.DataFrame([dict(obj_id="TIC 1", R_star=1.0, M_star=1.0)]).to_csv(tmp_path / "params_star.csv", index=False)
    pd.DataFrame([dict(period=3.5, t0=1501.0)]).to_csv(tmp_path / "candidates.csv", index=False)
    props = tmp_path / "vet.yaml"
    props.write_text(
        yaml.safe_dump(
            {"period": 3.5, "depth": 3.0, "depth_err": 0.2, "t0": 1501.0, "sectors": "[1]", "number": 1, "curve": 0}
        )
    )
    captured = {}

    class StopAfterLoad(Exception):
        pass

    class FakeVetter:
        def __init__(self, object_dir, vetting_dir, *args, **kwargs):
            self._object_dir = object_dir
            self._vetting_dir = vetting_dir
            self.watson = SimpleNamespace(object_dir=object_dir)

        def object_dir(self):
            return self._object_dir

        def vetting_dir(self):
            return self._vetting_dir

        def run(self, *args, candidate=None, **kwargs):
            captured["candidate"] = candidate.copy()
            raise StopAfterLoad()

    monkeypatch.setattr(vet_run, "Vetter", FakeVetter)
    with pytest.raises(StopAfterLoad):
        vet_run.run_vet(str(tmp_path), candidate=None, properties=str(props), cpus=1)
    assert captured["candidate"].iloc[0]["id"] == "TIC 1"
    assert captured["candidate"].iloc[0]["period"] == pytest.approx(3.5)


def test_tidal_properties_loads_without_dataframe_append(tmp_path, capsys):
    pd.DataFrame([dict(obj_id="TIC 1", M_star=1.0, M_star_lerr=0.05, M_star_uerr=0.05)]).to_csv(
        tmp_path / "params_star.csv", index=False
    )
    pd.DataFrame([dict(period=3.5, t0=1501.0)]).to_csv(tmp_path / "candidates.csv", index=False)
    props = tmp_path / "tidal.yaml"
    props.write_text(
        yaml.safe_dump({"period": 3.5, "depth": 3.0, "t0": 1501.0, "sectors": "[1]", "number": 1, "a": 0.045, "rad_p": 2.0})
    )
    tidal.run_tidal(str(tmp_path), candidate=None, properties=str(props))
    assert "Tidal Locking Time:" in capsys.readouterr().out


def test_fit_without_detrend_has_the_error_parameter():
    star = pd.DataFrame([dict(ld_a=0.4, ld_b=0.2)])
    assert "ln_err_flux_lc" in Fitter.__new__(Fitter).fill_instrument_params(star, "no")

