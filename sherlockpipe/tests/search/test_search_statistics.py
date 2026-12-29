"""Regression tests for search statistics, scoring selectors, and OI matching (offline)."""
from types import SimpleNamespace

import numpy as np
import pytest
from lcbuilder.star.starinfo import StarInfo

from sherlockpipe.scoring.QuorumSnrBorderCorrectedSignalSelector import QuorumSnrBorderCorrectedSignalSelector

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


def test_quorum_snr_accepts_a_clear_signal():
    results = {
        i: SimpleNamespace(snr=30.0, sde=20.0, fap=0, border_score=1.0, period=3.0, t0=1500.0)
        for i in range(3)
    }
    selection = QuorumSnrBorderCorrectedSignalSelector(1.2, 0.25).select(
        1, target(), None, 2, None, None, results, None, 120
    )
    assert selection.score == 1
