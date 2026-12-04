"""Adaptive moon grid (adaptive_grid): the period and phase grid follow the physical scenario of the target.

A hypothesis (P, alpha) puts the moon at tau cos(alpha + 2 pi (T_e - t0) / P) from the planet, tau = a_m / v_p.
The grid keeps the nearest point within tolerance x D of every hypothesis in the worst epoch, D the shortest moon
transit the model can produce; where 2 tau <= tolerance D one phase is enough. adaptive_grid False is the fixed grid
of tag emls-paper-v4 (period_grid_size log-spaced periods x 25 phases).
"""
import inspect

import numpy as np
import pytest

from sherlockpipe.exomoon import ExoMoonLeastSquares
from sherlockpipe.tests.exomoon import test_search_integrity as guard
from sherlockpipe.tests.exomoon.test_detection import continuous_curve

TOLERANCE = 0.25
DURATION = 0.4
SPAN = 1200.0


def kepler_tau(scale):
    """tau(P) = scale x P^(2/3), the Kepler scaling of a_m / v_p."""
    return lambda periods: scale * np.asarray(periods, dtype=float) ** (2 / 3)


def shortest(periods, taus, moon_motion):
    if not moon_motion:
        return np.full(len(periods), DURATION)
    return np.maximum(DURATION / (1 + 2 * np.pi * taus / periods), DURATION - 2 * taus)


def nearest_log_distance(values, grid):
    """Distance in ln of each value to the nearest point of the sorted grid."""
    ln_values, ln_grid = np.log(values), np.log(grid)
    right = np.clip(np.searchsorted(ln_grid, ln_values), 1, len(ln_grid) - 1)
    return np.minimum(np.abs(ln_values - ln_grid[right - 1]), np.abs(ln_grid[right] - ln_values))


@pytest.mark.parametrize('moon_motion', [False, True])
def test_the_grid_meets_the_shift_criterion(moon_motion):
    tau = kepler_tau(0.1)
    periods, alphas, counts, info = ExoMoonLeastSquares.adaptive_moon_grid(
        0.3, 60.0, tau, DURATION, SPAN, tolerance=TOLERANCE, moon_motion=moon_motion)

    assert periods[0] == 0.3 and periods[-1] == 60.0 and np.all(np.diff(periods) > 0)
    taus = tau(periods)
    d_min = shortest(periods, taus, moon_motion)
    resolvable = 2 * taus > TOLERANCE * d_min
    # Period: for every period of the range, the nearest grid period moves the moon by at most tolerance x D in
    # the last epoch.
    steps = np.diff(np.log(periods))
    assert np.all(steps <= ExoMoonLeastSquares.GRID_DLNP_MAX * 1.0001)
    fine = np.exp(np.linspace(np.log(0.3), np.log(60.0), 200001))
    distance = nearest_log_distance(fine, periods)
    fine_taus = tau(fine)
    fine_d_min = shortest(fine, fine_taus, moon_motion)
    fine_resolvable = 2 * fine_taus > TOLERANCE * fine_d_min
    shift = fine_taus * 2 * np.pi * SPAN / fine * distance
    assert np.all(shift[fine_resolvable] <= TOLERANCE * fine_d_min[fine_resolvable] * 1.01)
    # Phase: half a phase step moves the moon by at most tolerance x D, below the phase cap.
    assert len(alphas) == info["phases"] and alphas[0] == 0.0
    assert np.allclose(np.diff(alphas), 2 * np.pi / len(alphas))
    assert np.all(len(alphas) % counts == 0) and np.all(np.log2(counts) % 1 == 0)
    shift = taus * (2 * np.pi / counts) / 2
    assert np.all(shift[resolvable] <= TOLERANCE * d_min[resolvable] * 1.0001)
    assert np.all(counts[resolvable] >= 4) and np.all(counts[~resolvable] == 1)
    assert info["hypotheses"] == counts.sum() and info["rectangle"] == len(periods) * len(alphas)
    assert info["phases_capped"] is False


def test_moon_motion_needs_a_finer_grid():
    frozen = ExoMoonLeastSquares.adaptive_moon_grid(0.3, 60.0, kepler_tau(0.1), DURATION, SPAN, moon_motion=False)
    moving = ExoMoonLeastSquares.adaptive_moon_grid(0.3, 60.0, kepler_tau(0.1), DURATION, SPAN, moon_motion=True)
    assert moving[3]["hypotheses"] > frozen[3]["hypotheses"]
    assert moving[3]["shortest_duration"] < frozen[3]["shortest_duration"] == DURATION


def test_an_unresolvable_moon_collapses_the_phases():
    """2 tau <= tolerance D everywhere: one phase per period and the largest period step."""
    periods, alphas, counts, info = ExoMoonLeastSquares.adaptive_moon_grid(
        0.3, 60.0, kepler_tau(1e-4), DURATION, SPAN, tolerance=TOLERANCE)

    assert info["all_unresolvable"] is True and info["unresolvable_below"] is None
    assert np.all(counts == 1) and len(alphas) == ExoMoonLeastSquares.GRID_MIN_PHASES
    expected = int(np.ceil(np.log(60.0 / 0.3) / ExoMoonLeastSquares.GRID_DLNP_MAX)) + 1
    assert len(periods) == expected
    assert info["hypotheses"] == len(periods)


def test_the_unresolvable_short_periods_take_one_phase():
    periods, _, counts, info = ExoMoonLeastSquares.adaptive_moon_grid(0.3, 60.0, kepler_tau(0.01), DURATION, SPAN)
    edge = info["unresolvable_below"]
    assert 0.3 < edge < 60.0
    assert np.all(counts[periods < edge] == 1) and np.all(counts[periods >= edge] >= 4)


def test_the_phases_are_capped_and_the_cap_is_reported():
    _, alphas, counts, info = ExoMoonLeastSquares.adaptive_moon_grid(0.3, 60.0, kepler_tau(2.0), DURATION, SPAN)
    assert len(alphas) == ExoMoonLeastSquares.GRID_MAX_PHASES == counts.max()
    assert info["phases_capped"] is True and info["phases_needed_max"] > len(alphas)


def test_a_short_range_keeps_the_spectrum_kernel():
    periods, _, _, _ = ExoMoonLeastSquares.adaptive_moon_grid(10.0, 10.05, kepler_tau(1e-4), DURATION, SPAN,
                                                              min_periods=ExoMoonLeastSquares.SPECTRUM_KERNEL)
    assert len(periods) == ExoMoonLeastSquares.SPECTRUM_KERNEL


def test_bad_tolerances_are_refused(tmp_path):
    with pytest.raises(ValueError, match='grid_tolerance'):
        ExoMoonLeastSquares.adaptive_moon_grid(0.3, 60.0, kepler_tau(0.1), DURATION, SPAN, tolerance=0)
    t0s, time, flux, flux_err, duration, _ = guard.planet_curve(3)
    with pytest.raises(ValueError, match='grid_tolerance'):
        guard.build(flux, time, flux_err, tmp_path, t0s, duration, grid_tolerance=-1.0)


def test_adaptive_grid_is_the_class_default():
    parameters = inspect.signature(ExoMoonLeastSquares.__init__).parameters
    assert parameters['adaptive_grid'].default is True
    assert parameters['grid_tolerance'].default == 0.25


def test_the_phase_subsets_fill_the_rectangle():
    counts = np.array([1, 2, 4])
    inputs = ['p0a0', 'p1a0', 'p1a2', 'p2a0', 'p2a1', 'p2a2', 'p2a3']
    residuals = [(i,) for i in range(len(inputs))]

    full_inputs, full_residuals, evaluated = ExoMoonLeastSquares.fill_phase_subsets(4, counts, inputs, residuals)

    assert full_inputs == ['p0a0'] * 4 + ['p1a0', 'p1a0', 'p1a2', 'p1a2'] + ['p2a0', 'p2a1', 'p2a2', 'p2a3']
    assert [r[0] for r in full_residuals] == [0, 0, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6]
    assert evaluated.tolist() == [[True, True, True], [False, False, True], [False, True, True],
                                  [False, False, True]]
    with pytest.raises(ValueError, match='phase subsets'):
        ExoMoonLeastSquares.fill_phase_subsets(4, counts, inputs[:-1], residuals[:-1])


def fixed_system(tmp_path, **kwargs):
    t0s, time, flux, flux_err, duration, _ = guard.planet_curve(3)
    emls = guard.build(flux, time, flux_err, tmp_path, t0s, duration, **kwargs)
    emls.models = [(1.0, np.array([-1.0, 1.0]), np.array([0.999, 0.999]))]
    emls.cpus = 1
    return emls


def test_the_fixed_grid_is_the_v4_grid(tmp_path):
    emls = fixed_system(tmp_path, adaptive_grid=False)
    periods, alphas, inputs, residuals = emls.grid_search(progress=False)

    min_period = ExoMoonLeastSquares.compute_min_moon_period(emls.max_moon_density, emls.planet_mass,
                                                             emls.planet_radius, emls.max_radius)
    expected = ExoMoonLeastSquares.compute_moon_period_grid(min_period, emls.max_moon_period(emls.planet_mass),
                                                            samples=guard.PERIOD_GRID, mode="log")
    assert np.array_equal(periods, expected)
    assert np.array_equal(alphas, np.linspace(0, np.pi * 2 - np.pi * 2 / 25, 25))
    assert len(inputs) == len(residuals) == guard.PERIOD_GRID * 25
    assert [(i.moon_period, i.moon_alpha) for i in inputs[:26]] == \
        [(periods[0], a) for a in alphas] + [(periods[1], alphas[0])]
    assert emls.grid_evaluated is None and emls.grid_info is None


def test_the_adaptive_grid_search_evaluates_the_subsets(tmp_path, caplog, monkeypatch):
    emls = fixed_system(tmp_path, adaptive_grid=True, grid_tolerance=2.0)
    evaluated_inputs = []
    original = ExoMoonLeastSquares.fill_phase_subsets

    def spy(alpha_count, phase_counts, search_inputs, all_residuals):
        evaluated_inputs.extend(search_inputs)
        return original(alpha_count, phase_counts, search_inputs, all_residuals)

    monkeypatch.setattr(ExoMoonLeastSquares, 'fill_phase_subsets', staticmethod(spy))
    with caplog.at_level('INFO'):
        periods, alphas, inputs, residuals = emls.grid_search(progress=False)

    info = emls.grid_info
    assert len(periods) == info["periods"] and len(alphas) == info["phases"]
    assert len(evaluated_inputs) == info["hypotheses"] < info["rectangle"] == len(inputs) == len(residuals)
    assert emls.grid_evaluated.shape == (len(alphas), len(periods))
    assert emls.grid_evaluated.sum() == info["hypotheses"]
    # Each evaluated cell holds its own hypothesis, with the alpha index varying fastest.
    flat = emls.grid_evaluated.T.ravel()
    for index in np.flatnonzero(flat)[::37]:
        assert inputs[index].moon_period == periods[index // len(alphas)]
        assert inputs[index].moon_alpha == alphas[index % len(alphas)]
    assert len(emls.evaluated_residuals(residuals)) == info["hypotheses"]
    assert any(r.getMessage().startswith("Moon grid (adaptive, shift <= 2.00") for r in caplog.records)


def test_the_selection_takes_only_evaluated_cells(tmp_path):
    emls = fixed_system(tmp_path, adaptive_grid=True, grid_tolerance=2.0)
    periods, alphas, _, residuals = emls.grid_search(progress=False)
    matrix = emls.snr_matrix(residuals, len(alphas), len(periods))
    evaluated = np.where(emls.grid_evaluated & np.isfinite(matrix), matrix, -np.inf)
    _, best_column = np.unravel_index(np.argmax(evaluated), matrix.shape)
    # A filled cell above every evaluated one must not be selected: it is no hypothesis.
    filled = tuple(np.argwhere(~emls.grid_evaluated)[0])
    matrix[filled] = np.max(evaluated) + 100

    best = emls.select_best(periods, alphas, matrix)

    assert best[0] == best_column
    assert np.max(evaluated) <= best[3] < matrix[filled]


@pytest.fixture(scope='module')
def adaptive_moon_run(tmp_path_factory):
    t0s, time, flux, flux_err, duration = continuous_curve(3, moon_radius=3.0)
    emls = guard.build(flux, time, flux_err, tmp_path_factory.mktemp('adaptive'), t0s, duration,
                       adaptive_grid=True, grid_tolerance=2.0, null_runs=4, null_stop_fap=None,
                       exposure_time='auto')  # module scope: the old class default
    calls = []
    original = ExoMoonLeastSquares.grid_search

    def recording(self, progress=True):
        result = original(self, progress)
        calls.append((self is emls, len(result[0]), len(result[1]), self.grid_evaluated is not None,
                      None if self.grid_info is None else self.grid_info["hypotheses"], list(result[0])))
        return result

    ExoMoonLeastSquares.grid_search = recording
    try:
        emls.run()
    finally:
        ExoMoonLeastSquares.grid_search = original
    return emls, calls


def test_the_nulls_use_the_adaptive_grid_of_the_search(adaptive_moon_run):
    emls, calls = adaptive_moon_run
    real = [call for call in calls if call[0]]
    nulls = [call for call in calls if not call[0]]
    assert len(real) == 1 and len(nulls) == len(emls.null_snrs) >= 3
    for call in calls:
        assert call[3] is True  # every search, real or null, evaluated the adaptive subsets
    # The null epochs span about the same time as the real ones, so the grid barely moves.
    for call in nulls:
        assert call[1] == pytest.approx(real[0][1], rel=0.05) and call[2] == real[0][2]


def test_the_adaptive_search_finds_the_moon(adaptive_moon_run):
    emls, calls = adaptive_moon_run
    assert emls.max_snr > 10
    assert emls.grid_evaluated.shape == (emls.grid_info["phases"], emls.grid_info["periods"])
    real = [call for call in calls if call[0]][0]
    assert emls.recovered_period in set(real[5])
    assert emls.planet_bounds_hypotheses is None or \
        emls.planet_bounds_hypotheses["hypotheses"] == emls.grid_info["hypotheses"]
