"""Approximate grid (`approximate_grid_search`): every hypothesis ranked by the approximate joint fit, the best ranked
scored exactly. Default of the null and scrambled searches (approximate_nulls); optional in the real search.

The approximate SNR is the unconstrained joint fit of `split_stacked` with one upper clip of the whole stack, so it
must rank the exact maximum among the first hypotheses, and the approximate grid must then select the same hypothesis
with the same SNR as the exact grid.
"""
import inspect

import numpy as np
import pytest

from sherlockpipe import emls as emls_cli
from sherlockpipe.exomoon import ExoMoonLeastSquares
from sherlockpipe.tests.exomoon import test_search_integrity as guard
from sherlockpipe.tests.exomoon.test_detection import continuous_curve


def prepared_search(tmp_path, moon_radius=None, moon_motion=True, **kwargs):
    """A searched EMLS object (no nulls), ready for grid searches on its prepared curve."""
    t0s, time, flux, flux_err, duration = continuous_curve(3, moon_radius=moon_radius)
    emls = guard.build(flux, time, flux_err, tmp_path, t0s, duration, moon_motion=moon_motion, **kwargs)
    emls.null_runs = 0
    emls.run()
    return emls


def exact_scores(emls):
    period_grid, alpha_grid, inputs, residuals = emls.grid_search(progress=False)
    evaluated = emls.grid_evaluated
    snr = emls.snr_matrix(residuals, len(alpha_grid), len(period_grid))
    return period_grid, alpha_grid, inputs, residuals, snr, evaluated


@pytest.mark.parametrize("moon_motion", [True, False])
@pytest.mark.parametrize("moon_radius", [None, 2.5])
def test_the_approximate_snr_ranks_the_exact_maximum_first(tmp_path, moon_motion, moon_radius):
    emls = prepared_search(tmp_path, moon_radius=moon_radius, moon_motion=moon_motion)
    period_grid, alpha_grid, inputs, _ = emls.grid_hypotheses()
    # Every hypothesis as evaluated, without filling the adaptive grid (phase_counts None).
    _, _, _, residuals = emls.evaluate_hypotheses(period_grid, alpha_grid, list(inputs), None, progress=False)
    exact = np.array([residual[3] for residual in residuals], dtype=float)
    approximate = emls.approximate_snrs(inputs)
    assert approximate is not None and approximate.shape == exact.shape
    finite = np.isfinite(exact) & np.isfinite(approximate)
    assert np.corrcoef(exact[finite], approximate[finite])[0, 1] > 0.9
    order = np.argsort(-np.where(np.isfinite(approximate), approximate, -np.inf), kind="stable")
    rank = int(np.flatnonzero(order == int(np.nanargmax(exact)))[0]) + 1
    assert rank <= 10


@pytest.mark.parametrize("moon_radius", [None, 2.5])
def test_the_approximate_grid_selects_the_exact_hypothesis(tmp_path, moon_radius):
    emls = prepared_search(tmp_path, moon_radius=moon_radius)
    period_grid, alpha_grid, _, _, snr, _ = exact_scores(emls)
    exact_best = emls.select_best(period_grid, alpha_grid, snr)
    grid = emls.approximate_grid_search()
    approximate_best = emls.select_best(grid[0], grid[1], emls.snr_matrix(grid[3], len(grid[1]), len(grid[0])))
    assert approximate_best[:3] == exact_best[:3]
    assert approximate_best[3] == pytest.approx(exact_best[3], rel=1e-12)
    info = emls.approximate_info
    assert info["exact"] < info["hypotheses"] and info["exact"] >= info["exact_ranked"]
    # Only the exactly scored cells can be selected.
    assert emls.grid_evaluated.sum() == info["exact"]


def test_the_approximate_grid_scores_exactly_with_one_hypothesis_per_rank(tmp_path):
    """approximate_exact is the number of best ranked hypotheses; the best period adds its phases."""
    emls = prepared_search(tmp_path, approximate_exact=5)
    emls.approximate_grid_search()
    assert emls.approximate_info["exact_ranked"] == 5
    assert 5 <= emls.approximate_info["exact"] <= 5 + 25


def test_the_approximate_nulls_give_the_exact_null_snrs(tmp_path):
    t0s, time, flux, flux_err, duration = continuous_curve(3)
    snrs = {}
    for approximate in (False, True):
        (tmp_path / str(approximate)).mkdir()
        emls = guard.build(flux, time, flux_err, tmp_path / str(approximate), t0s, duration,
                           approximate_nulls=approximate, null_stop_fap=None, null_clear_fap=None)
        emls.null_runs = 8
        emls.run()
        snrs[approximate] = np.asarray(emls.null_snrs, dtype=float)
    assert len(snrs[True]) == len(snrs[False]) == 8
    assert np.allclose(snrs[True], snrs[False], rtol=1e-10, atol=0)


def test_the_approximate_search_keeps_the_exact_selection(tmp_path):
    t0s, time, flux, flux_err, duration = continuous_curve(3, moon_radius=2.5)
    results = {}
    for approximate in (False, True):
        (tmp_path / str(approximate)).mkdir()
        emls = guard.build(flux, time, flux_err, tmp_path / str(approximate), t0s, duration,
                           approximate_search=approximate)
        emls.null_runs = 0
        emls.run()
        results[approximate] = (emls.max_snr, emls.recovered_period, emls.recovered_alpha)
    assert results[True][1:] == results[False][1:]
    assert results[True][0] == pytest.approx(results[False][0], rel=1e-12)


def test_the_options_are_checked_and_reach_the_command_line():
    with pytest.raises(ValueError):
        guard.build(np.ones(10), np.arange(10.0), np.ones(10), "/tmp", [0.0], 0.3, approximate_exact=0)
    defaults = emls_cli.parse_args(["--candidate", "1", "--exposure_time", "auto"])
    assert defaults.exact_nulls is False and defaults.approximate_search is False and defaults.approximate_exact == 50
    chosen = emls_cli.parse_args(["--candidate", "1", "--exposure_time", "auto", "--exact_nulls", "--approximate_search",
                                  "--approximate_exact", "80"])
    assert chosen.exact_nulls and chosen.approximate_search and chosen.approximate_exact == 80
    # The class defaults (conftest wraps __init__; the signature follows __wrapped__).
    parameters = inspect.signature(ExoMoonLeastSquares.__init__).parameters
    assert parameters["approximate_nulls"].default is True
    assert parameters["approximate_search"].default is False and parameters["approximate_exact"].default == 50


# Parallel runs: the approximate nulls one search per process, and the approximate grid split by period; the results
# must be those of the serial run.

def nulls_with_cpus(tmp_path, cpus, null_runs, **kwargs):
    t0s, time, flux, flux_err, duration = continuous_curve(3)
    (tmp_path / str(cpus)).mkdir()
    emls = guard.build(flux, time, flux_err, tmp_path / str(cpus), t0s, duration, approximate_nulls=True, **kwargs)
    emls.cpus = cpus
    emls.null_runs = null_runs
    emls.run()
    return emls


def test_the_parallel_nulls_give_the_serial_null_snrs(tmp_path):
    serial = nulls_with_cpus(tmp_path, 1, 7, null_stop_fap=None, null_clear_fap=None)
    parallel = nulls_with_cpus(tmp_path, 3, 7, null_stop_fap=None, null_clear_fap=None)
    assert np.array_equal(np.asarray(serial.null_snrs), np.asarray(parallel.null_snrs))


def test_the_parallel_nulls_stop_where_the_serial_ones_stop(tmp_path):
    """The sequential stop applies in the serial order: same SNRs and the same stop, whatever the batch size."""
    serial = nulls_with_cpus(tmp_path, 1, 26)
    parallel = nulls_with_cpus(tmp_path, 4, 26)
    assert np.array_equal(np.asarray(serial.null_snrs), np.asarray(parallel.null_snrs))
    assert serial.null_stopped_early == parallel.null_stopped_early
    assert serial.null_stopped_clear == parallel.null_stopped_clear


def test_the_parallel_scrambled_nulls_give_the_serial_ones(tmp_path):
    t0s, time, flux, flux_err, duration = continuous_curve(3, epochs=9)
    snrs = {}
    for cpus in (1, 3):
        (tmp_path / str(cpus)).mkdir()
        emls = guard.build(flux, time, flux_err, tmp_path / str(cpus), t0s, duration, approximate_nulls=True,
                           null_stop_fap=None, null_clear_fap=None)
        emls.null_runs = 0
        emls.run()
        emls.cpus = cpus
        emls.scramble_runs = 5
        snrs[cpus] = emls.run_scrambled_nulls(emls.max_snr)
    assert len(snrs[1]) == 5 and np.array_equal(np.asarray(snrs[1]), np.asarray(snrs[3]))


def test_the_split_approximate_grid_gives_the_serial_one(tmp_path):
    emls = prepared_search(tmp_path)
    emls.cpus = 1
    serial = emls.approximate_grid_search()
    serial_evaluated = emls.grid_evaluated.copy()
    emls.cpus = 3
    emls.APPROXIMATE_PARALLEL_MIN = 0
    parallel = emls.approximate_grid_search()
    snr = lambda grid: emls.snr_matrix(grid[3], len(grid[1]), len(grid[0]))
    assert np.array_equal(serial_evaluated, emls.grid_evaluated)
    assert np.array_equal(snr(serial), snr(parallel), equal_nan=True)


def test_the_period_chunks_do_not_cut_a_period():
    class Hypothesis:
        def __init__(self, period):
            self.moon_period = period
    inputs = [Hypothesis(period) for period in np.repeat([1.0, 2.0, 3.0, 4.0, 5.0], [3, 1, 4, 2, 5])]
    chunks = ExoMoonLeastSquares.period_chunks(inputs, 3)
    assert chunks[0][0] == 0 and chunks[-1][1] == len(inputs)
    assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:]))
    for first, last in chunks[1:]:
        assert inputs[first].moon_period != inputs[first - 1].moon_period
