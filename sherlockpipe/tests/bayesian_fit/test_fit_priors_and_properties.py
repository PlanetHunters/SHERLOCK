"""Regression tests for Bayesian fit priors, detrend='no', and --properties loading (offline)."""
import pandas as pd
import pytest

from sherlockpipe.bayesian_fit.fitter import Fitter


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
