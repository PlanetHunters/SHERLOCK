"""The physical bounds of the planet corrections fitted with every moon hypothesis.

The joint fit of each hypothesis corrects the subtracted planet by linear terms: its depth, its
mid-times and its shape (b^2, u1, u2). Without bounds, a correction can make the planet
impossible (limb darkening outside the Kipping 2013 region, no transit, negative depth) and
leave a false moon behind. The constrained least squares must be the exact optimum, equal to
the unconstrained one inside the region and on its boundary outside it.
"""
import copy
import itertools

import numpy as np
import pytest
from scipy.optimize import minimize

from sherlockpipe.exomoon import ExoMoonLeastSquares
from sherlockpipe.exomoon.joint_fit import JointPlanetFit
from sherlockpipe.tests.exomoon.test_audit_fixes import run_to_search, system

NAMES = ["depth", "impact_squared", "u1", "u2", 0, 1]


def random_problem(rng, names=NAMES, n_points=400):
    """Normal equations of a random joint fit: constant, moon window and the planet terms of names."""
    n = len(names) + 2
    design = rng.normal(size=(n_points, n))
    design[:, 0] = 1.0
    design[:, 1] = (rng.random(n_points) < 0.2).astype(float)
    # Correlated planet terms, as the depth and shape columns are.
    design[:, 2:] = design[:, 2:] @ (np.eye(n - 2) + 0.6 * rng.normal(size=(n - 2, n - 2)))
    truth = rng.normal(scale=0.15, size=n)
    flux = design @ truth + rng.normal(scale=0.1, size=n_points)
    weights = np.full(n_points, 4.0)
    normal = design.T @ (weights[:, None] * design)
    right = design.T @ (weights * flux)
    inside_weight = float(np.sum(weights[design[:, 1] == 1]))
    return normal, right, inside_weight, float(np.sum(weights)) - inside_weight


def random_bounds(rng):
    return {"u1": float(rng.uniform(0.1, 0.6)), "u2": float(rng.uniform(0.0, 0.3)),
            "impact_squared": float(rng.uniform(0.0, 0.5)), "max_impact_squared": float(rng.uniform(0.6, 0.9)),
            "depth": float(rng.uniform(0.05, 0.5))}


def objective(normal, right, x):
    return 0.5 * x @ normal @ x - right @ x


def brute_force(normal, right, matrix, limits):
    """Exact constrained minimum by enumeration of every active set (small problems only)."""
    best, best_value = None, np.inf
    m, n = matrix.shape
    for size in range(m + 1):
        for active in itertools.combinations(range(m), size):
            active = list(active)
            if active and np.linalg.matrix_rank(matrix[active]) < len(active):
                continue
            kkt = np.block([[normal, matrix[active].T], [matrix[active], np.zeros((size, size))]])
            solution = np.linalg.solve(kkt, np.r_[right, limits[active]])
            x = solution[:n]
            if np.all(matrix @ x <= limits + 1e-9 * (1 + np.abs(limits))) and objective(normal, right, x) < best_value:
                best, best_value = x, objective(normal, right, x)
    return best


def solve(normal, right, names, inside_weight, outside_weight, bounds):
    return JointPlanetFit.solve_planet_normal(normal.copy(), right.copy(), list(names), len(names) + 2, inside_weight,
                                              outside_weight, bounds=bounds)


def full_coefficients(normal, right, fit, coefficients):
    """The constant and window of a solved fit given its planet coefficients (they are free, so exact)."""
    planet = coefficients[2:]
    head = np.linalg.solve(normal[:2, :2], right[:2] - normal[:2, 2:] @ planet)
    return np.r_[head, planet]


@pytest.mark.parametrize("seed", range(40))
def test_constrained_fit_is_the_exact_constrained_minimum(seed):
    rng = np.random.default_rng(seed)
    normal, right, inside_weight, outside_weight = random_problem(rng)
    bounds = random_bounds(rng)
    labels, matrix, limits = JointPlanetFit.planet_constraints(NAMES, bounds)
    fit, coefficients = solve(normal, right, NAMES, inside_weight, outside_weight, bounds)
    x = full_coefficients(normal, right, fit, coefficients)
    reference = brute_force(normal, right, matrix, limits)
    unconstrained = np.linalg.solve(normal, right)

    assert np.all(matrix @ x <= limits + 1e-10 * (1 + np.abs(limits)))
    np.testing.assert_allclose(x, reference, rtol=1e-7, atol=1e-9)
    # scipy's general solver never finds a lower chi-squared in the region.
    scipy_fit = minimize(lambda v: objective(normal, right, v), unconstrained, jac=lambda v: normal @ v - right,
                         constraints=[{"type": "ineq", "fun": lambda v: limits - matrix @ v, "jac": lambda v: -matrix}],
                         method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
    assert objective(normal, right, x) <= objective(normal, right, scipy_fit.x) + 1e-8 * abs(objective(normal, right, x))
    inside = bool(np.all(matrix @ unconstrained <= limits))
    if inside:
        assert fit["bounds_active"] == []
    else:
        assert fit["bounds_active"]
        active = [labels.index(label) for label in fit["bounds_active"]]
        np.testing.assert_allclose(matrix[active] @ x, limits[active], rtol=1e-9, atol=1e-12)


def test_the_random_problems_cover_both_sides_of_the_bounds():
    outside = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        normal, right, _, _ = random_problem(rng)
        _, matrix, limits = JointPlanetFit.planet_constraints(NAMES, random_bounds(rng))
        outside += bool(np.any(matrix @ np.linalg.solve(normal, right) > limits))
    assert 5 <= outside <= 35


def test_inside_the_region_the_fit_is_the_unconstrained_one_exactly():
    rng = np.random.default_rng(3)
    normal, right, inside_weight, outside_weight = random_problem(rng)
    # A region that holds the unconstrained solution: corrected u1 = 0.5, u2 = 0.1, b^2 = 0.3, depth 1.
    free = np.linalg.solve(normal, right)
    wide = {"u1": 0.5 - free[4], "u2": 0.1 - free[5], "impact_squared": 0.3 - free[3], "max_impact_squared": 0.9,
            "depth": 1.0 - free[2]}
    free_fit, free_coefficients = solve(normal, right, NAMES, inside_weight, outside_weight, None)
    fit, coefficients = solve(normal, right, NAMES, inside_weight, outside_weight, wide)

    assert fit["bounds_active"] == []
    assert np.array_equal(coefficients, free_coefficients)
    for key in ("depth", "t0_shifts", "epoch_depths", "shape", "inflation"):
        assert fit[key] == free_fit[key]
    assert "bounds_active" not in free_fit


def test_the_constrained_fit_is_deterministic():
    rng = np.random.default_rng(11)
    normal, right, inside_weight, outside_weight = random_problem(rng)
    bounds = {"u1": 0.0, "u2": 0.0, "impact_squared": 0.0, "max_impact_squared": 0.01, "depth": 0.0}
    first = solve(normal, right, NAMES, inside_weight, outside_weight, bounds)
    second = solve(normal, right, NAMES, inside_weight, outside_weight, bounds)

    assert first[0]["bounds_active"]
    assert np.array_equal(first[1], second[1])
    assert first[0] == second[0]


def test_frozen_inflation_of_a_correction_held_at_its_bound_is_that_of_the_fit_without_it():
    """free_inflation False (tags emls-paper-v2/v3): a correction at its bound is fixed, so the moon
    uncertainty is that of the fit without its column."""
    rng = np.random.default_rng(5)
    names = ["depth", 0, 1]
    normal, right, inside_weight, outside_weight = random_problem(rng, names)
    free = np.linalg.solve(normal, right)
    # The depth floor just above the free depth correction, so it is active.
    bounds = {"u1": 0.3, "u2": 0.2, "impact_squared": 0.1, "max_impact_squared": 0.9, "depth": -free[2] - 0.2,
              "free_inflation": False}
    fit, coefficients = solve(normal, right, names, inside_weight, outside_weight, bounds)
    keep = [0, 1, 3, 4]
    reduced_inverse = np.linalg.inv(normal[np.ix_(keep, keep)])
    expected = np.sqrt(reduced_inverse[1, 1] / (1 / inside_weight + 1 / outside_weight))

    assert fit["bounds_active"] == ["depth>=0"]
    assert coefficients[2] == pytest.approx(-bounds["depth"], abs=1e-12)
    assert fit["inflation"] == pytest.approx(expected, rel=1e-10)
    free_fit, _ = solve(normal, right, names, inside_weight, outside_weight, None)
    assert 1 <= fit["inflation"] < free_fit["inflation"]


def test_inflation_with_a_correction_held_at_its_bound_stays_that_of_the_free_fit():
    """Default: a bound changes the correction, not the moon uncertainty, which keeps the free-fit inflation."""
    rng = np.random.default_rng(5)
    names = ["depth", 0, 1]
    normal, right, inside_weight, outside_weight = random_problem(rng, names)
    free = np.linalg.solve(normal, right)
    bounds = {"u1": 0.3, "u2": 0.2, "impact_squared": 0.1, "max_impact_squared": 0.9, "depth": -free[2] - 0.2}
    fit, coefficients = solve(normal, right, names, inside_weight, outside_weight, bounds)
    free_fit, _ = solve(normal, right, names, inside_weight, outside_weight, None)

    assert fit["bounds_active"] == ["depth>=0"]
    assert coefficients[2] == pytest.approx(-bounds["depth"], abs=1e-12)
    assert fit["inflation"] == pytest.approx(free_fit["inflation"], rel=1e-12)


def test_a_moon_window_on_the_planet_cannot_take_the_planet_depth_through_the_bound():
    """The KOI-1792 null case (2026-11-24): the moon window is the planet transit, so the moon and the
    depth columns are nearly the same. The data want the planet gone (a depth correction below -k^2);
    the bound holds the planet at zero depth and the moon takes the dip. The free-fit inflation keeps
    the degeneracy, so the moon SNR stays low; the frozen constrained inflation drops it."""
    rng = np.random.default_rng(11)
    n = 400
    inside = np.zeros(n, bool)
    inside[150:250] = True
    planet = np.where(inside, 1.0, 0.0) * (1 + 0.02 * rng.normal(size=n))
    design = np.column_stack([np.ones(n), inside.astype(float), -planet])
    flux = 0.002 * planet + 1e-4 * rng.normal(size=n)
    normal, right = design.T @ design, design.T @ flux
    names = ["depth"]
    inside_weight, outside_weight = float(np.sum(inside)), float(np.sum(~inside))
    bounds = {"u1": 0.3, "u2": 0.2, "impact_squared": 0.1, "max_impact_squared": 0.9, "depth": 0.0014}
    fit, coefficients = solve(normal, right, names, inside_weight, outside_weight, bounds)
    frozen, _ = solve(normal, right, names, inside_weight, outside_weight, dict(bounds, free_inflation=False))
    free_fit, _ = solve(normal, right, names, inside_weight, outside_weight, None)

    assert fit["bounds_active"] == ["depth>=0"] and frozen["bounds_active"] == ["depth>=0"]
    assert coefficients[2] == pytest.approx(-0.0014, abs=1e-12)
    assert fit["inflation"] == pytest.approx(free_fit["inflation"], rel=1e-12)
    assert fit["inflation"] > 10 * frozen["inflation"]


def test_limb_darkening_ends_inside_the_kipping_region():
    rng = np.random.default_rng(8)
    names = ["u1", "u2", 0]
    normal, right, inside_weight, outside_weight = random_problem(rng, names)
    # References near the corner u1 = 0, u2 = 0 of the region, so the free fit leaves it.
    for u1, u2 in ((0.01, 0.0), (0.4, 0.55), (0.6, -0.29)):
        bounds = {"u1": u1, "u2": u2, "impact_squared": 0.1, "max_impact_squared": 0.9, "depth": 0.01}
        fit, _ = solve(normal, right, names, inside_weight, outside_weight, bounds)
        final_u1, final_u2 = u1 + fit["shape"]["u1"], u2 + fit["shape"]["u2"]
        assert final_u1 >= -1e-12 and final_u1 + final_u2 <= 1 + 1e-12 and final_u1 + 2 * final_u2 >= -1e-12


def test_singular_normal_equations_keep_the_bounds_on_the_kept_columns():
    rng = np.random.default_rng(2)
    normal, right, inside_weight, outside_weight = random_problem(rng)
    # u2 duplicates u1: the rank reduction drops it, the bounds still apply to u1 with u2 at zero.
    normal[5, :], normal[:, 5] = normal[4, :], normal[:, 4]
    right[5] = right[4]
    bounds = {"u1": 0.0, "u2": 0.0, "impact_squared": 0.0, "max_impact_squared": 0.01, "depth": 0.0}
    fit, coefficients = solve(normal, right, NAMES, inside_weight, outside_weight, bounds)

    assert "u2" not in fit["shape"] and coefficients[5] == 0
    labels, matrix, limits = JointPlanetFit.planet_constraints(["depth", "impact_squared", "u1", 0, 1], bounds)
    kept = coefficients[[0, 1, 2, 3, 4, 6, 7]]
    assert np.all(matrix[:, 2:] @ kept[2:] <= limits + 1e-12)


def test_without_shape_columns_only_the_depth_is_bounded():
    labels, matrix, limits = JointPlanetFit.planet_constraints(
        [("depth", 0), ("depth", 2), 0, 2], {"u1": 0.3, "u2": 0.2, "impact_squared": 0.1, "max_impact_squared": 0.9,
                                             "depth": 0.01})
    assert labels == ["depth>=0 (epoch 0)", "depth>=0 (epoch 2)"]
    assert matrix.shape == (2, 6) and np.all(limits == 0.01)


def test_an_unphysical_reference_starts_from_inside_the_region():
    rng = np.random.default_rng(4)
    normal, right, inside_weight, outside_weight = random_problem(rng)
    # Catalog limb darkening outside the region: the corrected one must still end inside.
    bounds = {"u1": -0.2, "u2": 0.9, "impact_squared": 0.3, "max_impact_squared": 0.8, "depth": 0.1}
    fit, coefficients = solve(normal, right, NAMES, inside_weight, outside_weight, bounds)
    _, matrix, limits = JointPlanetFit.planet_constraints(NAMES, bounds)
    x = full_coefficients(normal, right, fit, coefficients)

    assert np.all(matrix @ x <= limits + 1e-10)
    np.testing.assert_allclose(x, brute_force(normal, right, matrix, limits), rtol=1e-7, atol=1e-9)


def test_bounds_follow_the_subtracted_planet(tmp_path):
    emls = system(tmp_path)
    run_to_search(emls)
    emls.build_search_templates()
    bounds = emls.planet_bounds
    params = emls.null_planet_params()

    assert bounds["u1"] == params.u[0] and bounds["u2"] == params.u[1]
    assert bounds["depth"] == pytest.approx(params.rp ** 2)
    assert bounds["impact_squared"] == pytest.approx(emls.planet_shape_impact ** 2)
    assert not bounds["grazing"] and bounds["max_impact_squared"] == pytest.approx((1 - params.rp) ** 2)
    off = system(tmp_path, physical_planet_bounds=False)
    run_to_search(off)
    off.build_search_templates()
    assert off.planet_bounds is None


def test_the_search_keeps_an_impossible_limb_darkening_error_physical(tmp_path):
    """A shape residual that only a negative u1 fits: free, the fit follows it; bounded, u1 stays >= 0."""
    emls = system(tmp_path)
    inputs = run_to_search(emls)
    emls.build_search_templates()
    search_input = inputs[len(inputs) // 2]
    u1_column = emls.planet_shape_columns[:, 1]
    wrong = copy.copy(emls)
    wrong.flux = emls.flux - 0.6 * u1_column
    free = copy.copy(wrong)
    free.planet_bounds = None

    wrong.search(search_input)
    bounded_fit = wrong.last_planet_fit
    free.search(search_input)
    free_fit = free.last_planet_fit

    assert emls.ab[0] + free_fit["shape"]["u1"] < 0
    assert emls.ab[0] + bounded_fit["shape"]["u1"] >= -1e-12
    assert "u1>=0" in bounded_fit["bounds_active"] and "u1>=0" in wrong.last_planet_bounds_active


# Scores of the frozen paper code (tag emls-paper-v1, 66e5e8f) on the fixture of `unphysical_planet_residual`:
# (hypothesis index, residual, baseline, SNR, inflation, shape corrections, depth correction), exact reprs,
# with the exposure_time=None of conftest.py.
FROZEN_SCORES = [
    (0, 1343.005675244007, 1343.4840203430258, 0.9853670596612387, 3.6044232204035764,
     {'impact_squared': 0.30168739992795096, 'u1': -0.6050628691340314, 'u2': -0.008007493693332627},
     1.022108857955295e-05),
    (284, 1358.0992568679926, 1358.0992568679926, -0.08007523307846122, 2.813637418583377,
     {'impact_squared': 0.3013306451424037, 'u1': -0.607791592039723, 'u2': -0.0029367161301009424},
     3.2979104116167555e-05),
    (994, 1351.0625065918334, 1346.330862292833, 0.9220479814191601, 1.1783083903271818,
     {'impact_squared': 0.30140273530316786, 'u1': -0.6076235750890392, 'u2': -0.0030803150536708153},
     3.078364212517079e-05),
]


def unphysical_planet_residual(tmp_path, **kwargs):
    """The audit fixture with a planet residual that only u1 + 0.3 - 0.6 < 0 and a b^2 change fit."""
    emls = system(tmp_path, **kwargs)
    inputs = run_to_search(emls)
    emls.build_search_templates()
    wrong = copy.copy(emls)
    wrong.flux = emls.flux - 0.6 * emls.planet_shape_columns[:, 1] + 0.3 * emls.planet_shape_columns[:, 0]
    return wrong, inputs


def test_without_bounds_the_scores_are_those_of_the_frozen_code(tmp_path):
    wrong, inputs = unphysical_planet_residual(tmp_path, physical_planet_bounds=False,
                                               fold_start_from_input_duration=False, moon_motion=False)
    assert len(inputs) == 1000
    for index, residual, baseline, snr, inflation, shape, depth in FROZEN_SCORES:
        scores = wrong.search(inputs[index])
        fit = wrong.last_planet_fit
        assert (scores[0], scores[1], scores[3]) == (residual, baseline, snr)
        assert fit["inflation"] == inflation and fit["shape"] == shape and fit["depth"] == depth
        assert "bounds_active" not in fit and wrong.last_planet_bounds_active == ()


def test_with_bounds_the_same_hypotheses_stay_physical(tmp_path):
    wrong, inputs = unphysical_planet_residual(tmp_path)
    for index, *_ in FROZEN_SCORES:
        wrong.search(inputs[index])
        fit = wrong.last_planet_fit
        assert "u1>=0" in fit["bounds_active"]
        assert wrong.ab[0] + fit["shape"]["u1"] == pytest.approx(0.0, abs=1e-12)
        assert fit["inflation"] >= 1


def test_hypotheses_at_a_bound_are_counted_once_per_search(tmp_path, caplog):
    emls = system(tmp_path)
    emls.planet_bounds = {"u1": 0.3}
    scores = [(1.0, 1.0, 1.0, 1.0, False, ()), (1.0, 1.0, 1.0, 1.0, False, ("u1>=0", "depth>=0 (epoch 1)",
                                                                             "depth>=0 (epoch 2)")),
              (1.0, 1.0, 1.0, 1.0, False, ("u1>=0",))]
    with caplog.at_level("INFO"):
        emls.log_planet_bounds(scores)
    assert emls.planet_bounds_hypotheses == {"hypotheses": 3, "at_bound": 2, "by_bound": {"depth>=0": 1, "u1>=0": 2}}
    assert "physical bound in 2 of 3 hypotheses" in caplog.text
    emls.planet_bounds = None
    emls.log_planet_bounds(scores)
    assert emls.planet_bounds_hypotheses is None
