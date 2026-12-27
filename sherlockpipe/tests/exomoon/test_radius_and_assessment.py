"""Regression tests for audit items H15 (radius above the searched range) and I6 (dead assessment step).

H15: the reported radius is measured from the dip depth, so a dip deeper than the largest searched
moon is reported as measured and flagged. I6: the assessment module was never in the repository, so
the run states that no false-alarm assessment is applied instead of logging a traceback.
"""
import logging
import os

import pytest

from sherlockpipe.tests.exomoon import test_search_integrity as guard

MAX_RADIUS = 4.0  # the guard system searches moons of 1-4 R_earth


def test_dip_deeper_than_the_searched_range_is_flagged(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        emls = guard.execute(tmp_path, moon_radius=6.0)

    assert emls.best_snr_radius > MAX_RADIUS
    assert emls.best_snr_radius_above_range
    assert any('above the searched range' in record.getMessage() for record in caplog.records)


def test_moon_inside_the_searched_range_is_not_flagged(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        emls = guard.execute(tmp_path, moon_radius=3.0)

    assert emls.best_snr_radius <= MAX_RADIUS
    assert not emls.best_snr_radius_above_range
    assert not any('above the searched range' in record.getMessage() for record in caplog.records)


def test_run_states_that_no_assessment_is_applied(tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        guard.execute(tmp_path)

    messages = [record.getMessage() for record in caplog.records]
    assert any(message.startswith('No false-alarm probability') for message in messages)
    assert not any('exomoon_ir' in message or 'assess_candid' in message for message in messages)
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)
    assert not os.path.exists(tmp_path / 'emls_assessment.json')


def patch_tidal_bounds(monkeypatch, prograde, retrograde):
    import sherlockpipe.exomoon.search as search
    monkeypatch.setattr(search, 'max_surviving_moon_radius',
                        lambda *args, retrograde_bound=retrograde, **kwargs:
                        retrograde_bound if kwargs.get('retrograde') else prograde)


def test_moon_above_both_tidal_bounds_is_searched_and_only_warned(tmp_path, caplog, monkeypatch):
    patch_tidal_bounds(monkeypatch, 1.0, 1.5)
    with caplog.at_level(logging.INFO):
        emls = guard.execute(tmp_path, moon_radius=3.0)

    assert (emls.max_surviving_moon_radius, emls.max_surviving_moon_radius_retrograde) == (1.0, 1.5)
    assert emls.max_radius == MAX_RADIUS
    assert emls.best_snr_radius > 1.5
    assert emls.best_snr_radius_above_tidal_survival and emls.best_snr_radius_above_tidal_survival_retrograde
    messages = [record.getMessage() for record in caplog.records]
    assert any(message.startswith('Prograde moons above 1.00 R_earth; retrograde (captured, inward-migrating) moons '
                                  'above 1.50 R_earth are unlikely to survive') for message in messages)
    assert any('above the largest moon that survives tidal migration, 1.00 R_earth prograde and 1.50 R_earth '
               'retrograde' in message for message in messages)


def test_moon_between_the_bounds_is_warned_as_a_possible_captured_retrograde_moon(tmp_path, caplog, monkeypatch):
    patch_tidal_bounds(monkeypatch, 1.0, 10.0)
    with caplog.at_level(logging.WARNING):
        emls = guard.execute(tmp_path, moon_radius=3.0)

    assert emls.best_snr_radius_above_tidal_survival
    assert not emls.best_snr_radius_above_tidal_survival_retrograde
    messages = [record.getMessage() for record in caplog.records]
    assert any('plausible as a captured retrograde moon' in message for message in messages)
    assert not any('above the largest moon that survives' in message for message in messages)


def test_prograde_only_search_warns_on_the_prograde_bound(tmp_path, caplog, monkeypatch):
    patch_tidal_bounds(monkeypatch, 1.0, 10.0)
    with caplog.at_level(logging.WARNING):
        emls = guard.execute(tmp_path, moon_radius=3.0, retrograde=False)

    assert not emls.search_retrograde
    messages = [record.getMessage() for record in caplog.records]
    assert any('above the largest moon that survives tidal migration, 1.00 R_earth prograde even' in message
               for message in messages)
    assert not any('retrograde' in message for message in messages if 'tidal' in message)


def test_moon_below_the_tidal_survival_radius_is_not_warned(tmp_path, caplog, monkeypatch):
    patch_tidal_bounds(monkeypatch, 10.0, 20.0)
    with caplog.at_level(logging.INFO):
        emls = guard.execute(tmp_path, moon_radius=3.0)

    assert not emls.best_snr_radius_above_tidal_survival
    messages = [record.getMessage() for record in caplog.records]
    assert not any('survive tidal migration' in message or 'survives tidal migration' in message
                   for message in messages)


def test_measured_radius_has_an_error_and_the_dip_carries_an_injected_moon(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        emls = guard.execute(tmp_path, moon_radius=3.0)

    assert 0 < emls.best_snr_radius_err < emls.best_snr_radius
    assert emls.best_snr_radius_upper > emls.best_snr_radius
    assert emls.moon_dip_fraction >= 0.5
    assert not any('planet wobble carries' in record.getMessage() for record in caplog.records)


def test_no_dip_is_reported_as_an_upper_limit_not_as_zero():
    from types import SimpleNamespace
    from sherlockpipe.exomoon.report import _radius_text
    assert _radius_text(SimpleNamespace(best_snr_radius=0.0, best_snr_radius_err=float("nan"),
                                        best_snr_radius_upper=2.17)) == "no dip, < 2.17 R_earth (2 sigma)"
    assert _radius_text(SimpleNamespace(best_snr_radius=1.45, best_snr_radius_err=0.16,
                                        best_snr_radius_upper=1.86)) == "1.45 +- 0.16 R_earth"


def test_a_signal_the_wobble_carries_has_no_dip_share():
    """A brightening where the moon should dip (v0 < 0) with a planet shift pattern (v1 > 0), as on Kepler-108 c: the
    joint bounded fit still finds a signal, through the smallest moon the wobble bound allows, the dip alone none."""
    from sherlockpipe.exomoon.moving import _bounded_best
    m00, m11, m01, v0, v1 = 1.0e8, 50.0, -5.0e3, -2.0e4, 400.0
    joint = _bounded_best(m00, m11, m01, v0, v1, 3e-4, 0.2, 2e5)
    dip = _bounded_best(m00, 0.0, 0.0, v0, 0.0, 3e-4, 0.0, 2e5)
    assert joint[0] > 0 and joint[2] > 0 and joint[2] == pytest.approx(min(0.2, 2e5 * joint[1] ** 1.5), rel=1e-6)
    assert dip[0] == 0.0
