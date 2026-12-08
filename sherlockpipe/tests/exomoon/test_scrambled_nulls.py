"""Scrambled-phase nulls (referee comment M1): searches on the real epochs with the moon phases
permuted between epochs keep every planet residual and remove only the coherence of a moon orbit.
"""
import numpy as np
import pytest

import sherlockpipe.exomoon as exomoon
from sherlockpipe.tests.exomoon import test_search_integrity as guard


def scrambled_run(tmp_path, moon_radius=None, residual=None, **kwargs):
    t0s, time, flux, flux_err, duration, params = guard.planet_curve(3)
    if moon_radius is not None:
        flux = guard.with_moon(flux, time, t0s, params, moon_radius)
    if residual is not None:
        # The same dip at the centre of every transit: a planet-model error, not a moon.
        depth, width = residual
        for t0 in t0s:
            flux[np.abs(time - t0) < width / 2] -= depth
    emls = guard.build(flux, time, flux_err, tmp_path, t0s, duration, **kwargs)
    emls.run()
    return emls


def best_snr(emls):
    periods, alphas, _, residuals = emls.grid_search(progress=False)
    return emls.select_best(periods, alphas, emls.snr_matrix(residuals, len(alphas), len(periods)))[3]


@pytest.fixture(scope='module')
def moon_scrambled(tmp_path_factory):
    return scrambled_run(tmp_path_factory.mktemp('moon_scrambled'), moon_radius=3.0, scramble_runs=20,
                         scramble_trigger_fap=None, exposure_time='auto')  # module scope: old default


@pytest.fixture(scope='module')
def residual_scrambled(tmp_path_factory):
    return scrambled_run(tmp_path_factory.mktemp('residual_scrambled'), residual=(1.5e-3, 0.05), scramble_runs=20,
                         scramble_trigger_fap=None, exposure_time='auto')


def test_an_identity_phase_map_is_the_real_search(moon_scrambled):
    emls = moon_scrambled
    assert emls.moon_phase_map is None  # restored after the scrambled searches
    emls.moon_phase_map = {float(t0): float(t0) for t0 in emls.bary_t0s}
    try:
        assert best_snr(emls) == pytest.approx(emls.max_snr, rel=1e-9)
    finally:
        emls.moon_phase_map = None
        emls._search_stack_cache = None
    assert best_snr(emls) == pytest.approx(emls.max_snr, rel=1e-9)


def test_a_coherent_moon_passes_the_scrambled_nulls(moon_scrambled):
    emls = moon_scrambled
    assert len(emls.scramble_snrs) == 20 and emls.scramble_stopped_early is False
    assert max(emls.scramble_snrs) < emls.max_snr
    assert emls.scramble_passed is True
    assert emls.detected is None  # no pseudo-epoch nulls requested: the scrambled ones do not detect


def test_a_constant_planet_residual_fails_the_scrambled_nulls(residual_scrambled):
    emls = residual_scrambled
    # The scrambled searches find the residual as well as the real one does.
    assert np.median(emls.scramble_snrs) > 0.8 * emls.max_snr
    # With moon_motion each epoch's window has its own duration, which fits the 1.2 h residual dip better in the
    # real search (SNR 6.86 against 5.78 frozen; scrambled maximum 7.15 against 6.50): the false-alarm probability
    # drops from 0.59 to 0.058, its bootstrap upper value (the one the decision uses) is 0.11, still ten times the
    # 0.01 threshold.
    assert emls.scramble_fap > 0.03
    assert emls.scramble_fap_upper > 5 * emls.fap_threshold
    assert emls.scramble_passed is False


def test_scrambling_moves_the_moon_but_not_the_data(moon_scrambled):
    emls = moon_scrambled
    search_input = emls.search_input(emls.recovered_period, emls.recovered_alpha, emls.planet_mass,
                                      emls.recovered_period, emls.planet_impact_param)
    epochs = [float(t0) for t0 in emls.bary_t0s]
    real = emls.split_scenarios(search_input, emls.time, emls.flux, emls.flux_err, emls.bary_t0s)
    emls.moon_phase_map = dict(zip(epochs, epochs[1:] + epochs[:1]))
    try:
        scrambled = emls.split_scenarios(search_input, emls.time, emls.flux, emls.flux_err, emls.bary_t0s)
    finally:
        emls.moon_phase_map = None
    # Same points (up to the upper clipping, which depends on the window), but the moon window no
    # longer follows the moon: the window depth drops.
    assert len(scrambled[0]) == pytest.approx(len(real[0]), rel=0.02)
    real_depth = np.mean(real[5]) - np.mean(real[2])
    scrambled_depth = np.mean(scrambled[5]) - np.mean(scrambled[2])
    assert real_depth > 2 * scrambled_depth


def test_scrambled_nulls_need_the_trigger(tmp_path):
    emls = scrambled_run(tmp_path, scramble_runs=20)  # trigger 0.1 but no pseudo-epoch FAP
    assert emls.scramble_snrs is None and emls.scramble_passed is None


def test_too_few_epochs_give_no_scrambled_nulls(moon_scrambled):
    emls = moon_scrambled
    saved = emls.bary_t0s
    emls.bary_t0s = saved[:exomoon.MIN_SCRAMBLE_EPOCHS - 1]
    try:
        assert emls.run_scrambled_nulls(emls.max_snr) == []
    finally:
        emls.bary_t0s = saved


def test_negative_scramble_runs_are_rejected(tmp_path):
    t0s, time, flux, flux_err, duration, _ = guard.planet_curve(3)
    with pytest.raises(ValueError, match='scramble_runs'):
        guard.build(flux, time, flux_err, tmp_path, t0s, duration, scramble_runs=-1)


@pytest.fixture(scope='module')
def moving_scrambled(tmp_path_factory):
    # With the moving-moon search the scrambled searches rerun it too (PLATO 2026-12-04: 119 of 124 candidates were
    # set by the moving statistic while the scrambled nulls only reran the template search).
    return scrambled_run(tmp_path_factory.mktemp('moving_scrambled'), moon_radius=3.0, scramble_runs=8,
                         scramble_trigger_fap=None, exposure_time='auto', moving_moon=True)


def test_scrambled_moving_prep_permutes_only_the_phase_epochs():
    prep = {'epochs': np.array([1.0, 2.0, 3.0]), 'dt': np.arange(4.0), 'binned': {'epochs': np.array([1.0, 2.0, 3.0])}}
    out = exomoon.nulls.scrambled_moving_prep(prep, [2, 0, 1])
    assert list(out['epochs']) == [3.0, 1.0, 2.0] and list(out['binned']['epochs']) == [3.0, 1.0, 2.0]
    assert out['dt'] is prep['dt'] and list(prep['epochs']) == [1.0, 2.0, 3.0]  # data shared, input untouched


def test_scrambled_nulls_rerun_the_moving_search(moving_scrambled):
    emls = moving_scrambled
    assert emls.moving_result is not None
    assert len(emls.scramble_parts) == len(emls.scramble_snrs) == 8
    for statistic, template, moving in emls.scramble_parts:
        # the template search is not rerun inside the scrambled searches by default (null_templates False)
        assert np.isfinite(moving) and np.isnan(template) and statistic == pytest.approx(moving)
    assert emls.scramble_snrs == pytest.approx([part[0] for part in emls.scramble_parts])
    assert emls.moving_prep is None  # released after the scrambled searches


def test_an_identity_scramble_is_the_real_moving_search(moving_scrambled, tmp_path):
    # templates=True: the whole template grid, as the scrambled template search scores it
    emls = scrambled_run(tmp_path, moon_radius=3.0, exposure_time='auto', moving_moon=True, null_templates=True,
                         templates=True)
    identity = list(range(len(emls.bary_t0s)))
    phase_map = {float(t0): float(t0) for t0 in emls.bary_t0s}
    statistic, template, moving = emls.scrambled_statistic(phase_map, identity)
    assert moving == pytest.approx(emls.moving_result['snr'], rel=1e-9)
    assert template == pytest.approx(emls.max_snr, rel=1e-9)
    assert statistic == pytest.approx(emls.detection_statistic, rel=1e-9)


def test_a_coherent_moon_passes_the_moving_scrambled_nulls(moving_scrambled):
    emls = moving_scrambled
    assert max(part[2] for part in emls.scramble_parts) < emls.moving_result['snr']
    assert emls.scramble_passed is not False


class _Verdict(exomoon.nulls.NullDistribution):
    null_seed = 0
    fap_threshold = 0.01

    def __init__(self, snrs, clear=False, early=False):
        self.scramble_snrs, self.scramble_stopped_clear, self.scramble_stopped_early = list(snrs), clear, early


@pytest.mark.parametrize('snrs, observed, clear, expected', [
    (np.linspace(40, 49, 100), 50.0, False, True),    # above all 100, close behind: the rank passes (Gumbel would not)
    (np.r_[np.linspace(40, 49, 99), 51.0], 50.0, False, False),  # one scrambled search reaches it
    (np.linspace(40, 49, 20), 50.0, False, None),     # above all 20, but 1/21 cannot reach 0.01
    (np.linspace(40, 49, 20), 50.0, True, True),      # stopped because the signal is clear
    (np.r_[np.linspace(40, 49, 19), 55.0], 50.0, False, False),
])
def test_the_scrambled_verdict_is_the_empirical_rank(snrs, observed, clear, expected):
    verdict = _Verdict(snrs, clear=clear)
    verdict.assess_scrambled_false_alarm(observed)
    assert verdict.scramble_passed is expected
