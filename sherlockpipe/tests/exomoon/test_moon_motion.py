"""The moon keeps moving during the planet-moon offset (moon_motion, 2026-11-23, audit items G3, G4).

The frozen paper model put the moon of epoch e at tau cos(phi_e) from the planet mid-transit, with
the moon phase phi_e frozen at that mid-transit. The moon moves on during the offset, so it crosses
the stellar centre line at the root of Delta = tau cos(phi_e + 2 pi Delta / P), and the star at its
own projected speed, so its transit lasts longer or shorter than at the planet speed. moon_motion
(default True) follows both; False keeps the frozen model bit for bit.
"""
import copy
import hashlib

import numpy as np
import pytest

import sherlockpipe.exomoon.injection as injection_module
from sherlockpipe.exomoon import ExoMoonLeastSquares, M_earth_to_M_sun
from sherlockpipe.exomoon.orbits import MoonOrbits
from sherlockpipe.tests.exomoon.test_audit_fixes import LD, PERIOD, PLANET_RADIUS, SMA, light_curve
from sherlockpipe.tests.exomoon.test_moon_orbit import JUPITER, system


def brute_force_roots(phase, tau, omega, level):
    """Every root of Delta - tau cos(phase + omega Delta) = level on a dense grid."""
    x = np.linspace(level - tau, level + tau, 400001)
    y = x - tau * np.cos(phase + omega * x) - level
    change = np.flatnonzero(np.sign(y[:-1]) != np.sign(y[1:]))
    return x[change] - y[change] * (x[change + 1] - x[change]) / (y[change + 1] - y[change])


@pytest.mark.parametrize("kappa", [0.05, 0.64, 0.95, 0.999, 1.5, 3.0, 8.0])
def test_the_implicit_offset_is_the_crossing_root(kappa):
    """kappa = v_m / v_p: one root below 1, several above; 'nearest' (to the frozen offset), 'first', 'last'."""
    rng = np.random.default_rng(int(kappa * 1000))
    tau = 1.3
    omega = kappa / tau
    phase = rng.uniform(0, 2 * np.pi, 40)
    for level, pick in ((0.0, "nearest"), (-0.2, "first"), (0.2, "last")):
        solved = MoonOrbits.solve_moon_offset(phase, tau, omega, level, pick)
        for value, phi in zip(solved, phase):
            roots = brute_force_roots(phi, tau, omega, level)
            if kappa < 1:
                assert len(roots) == 1
            expected = {"first": roots[0], "last": roots[-1]}.get(
                pick, roots[np.argmin(np.abs(roots - level - tau * np.cos(phi + omega * level)))])
            assert value == pytest.approx(expected, abs=1e-7)



@pytest.mark.parametrize("kappa", [1.5, 3.0, 8.0])
def test_a_moon_turning_at_the_bracket_end_keeps_its_root(kappa):
    """A fast moon that turns exactly at level + tau (g(hi) rounds to 0 or below) still gets one offset per epoch.

    The 2026-11-27 v5 calibration lost that root in one Kepler-1514 b injection (shapes (6,) and (7,))."""
    rng = np.random.default_rng(int(kappa * 10))
    for _ in range(300):
        tau = rng.uniform(0.5, 3.4)
        omega = kappa / tau
        level = rng.choice([0.0, -0.2, 0.2])
        pick = {0.0: "nearest", -0.2: "first", 0.2: "last"}[level]
        phase = np.array([(-omega * (level + tau)) % (2 * np.pi), 0.3])
        solved = MoonOrbits.solve_moon_offset(phase, tau, omega, level, pick)
        assert len(solved) == 2
        assert np.all(np.abs(solved - level) <= tau + 1e-9)
        if pick == "last":
            assert solved[0] == pytest.approx(level + tau, abs=1e-7)

def test_a_slow_moon_has_the_frozen_offsets():
    """|Delta - tau cos(phi)| <= tau kappa |cos sin| = tau kappa / 2 to first order: the frozen model is the small
    v_m / v_p limit."""
    phase = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    tau = 1.0
    for kappa in (1e-2, 1e-3, 1e-4):
        delta = MoonOrbits.solve_moon_offset(phase, tau, kappa / tau)
        error = np.max(np.abs(delta - tau * np.cos(phase)))
        assert error < 0.51 * kappa * tau
        assert error > 0.45 * kappa * tau


def test_the_duration_follows_the_crossing_speed(tmp_path):
    """The crossing speed is v_p + dx/dt: the duration scale is 1 / (1 + kappa sin(phase)) up to O(h^2), and the
    window centre is off the crossing by the moon's acceleration, at most kappa omega h^2 / (1 - kappa)^3."""
    emls = system(tmp_path, JUPITER, 11.2, 218.0)
    emls.moon_motion = True
    tau, half, period = 1.5, 0.02, 15.0
    epochs = np.asarray(emls.planet_t0 + np.arange(8) * 218.0)
    crossing, centre, scale = emls.moon_crossing_offsets(period, 0.3, tau, half, epochs)
    phase = 0.3 + ((epochs - emls.planet_t0) % period) / period * 2 * np.pi
    kappa = 2 * np.pi * tau / period
    exact_phase = phase + 2 * np.pi * crossing / period
    assert scale == pytest.approx(1 / (1 + kappa * np.sin(exact_phase)), rel=2e-3)
    assert np.max(np.abs(centre - crossing)) <= 1.1 * kappa * 2 * np.pi / period * half ** 2 / (1 - kappa) ** 3
    emls.moon_motion = False
    frozen = emls.moon_crossing_offsets(period, 0.3, tau, half, epochs)
    assert np.array_equal(frozen[0], np.cos(phase) * tau) and np.array_equal(frozen[2], np.ones(8))


def pandora_model(emls, period, alpha, retrograde, moon_mass=1e-3):
    """The Pandora model EMLS injects for its largest searched moon (moon_model is wrapped to keep the parameters)."""
    captured = {}
    original = injection_module.pandora.moon_model

    def keep(params):
        captured["params"] = copy.copy(params)
        return original(params)
    injection_module.pandora.moon_model = keep
    try:
        time = np.concatenate([t0 + np.linspace(-0.1, 0.1, 11) for t0 in emls.bary_t0s])
        emls.inject_moon(time, np.ones(len(time)), np.full(len(time), 1e-4), emls.bary_t0s,
                         emls.planet_semimajor_axis, 0.0, emls.max_radius, period, moon_mass, initial_alpha=alpha,
                         retrograde=retrograde)
    finally:
        injection_module.pandora.moon_model = original
    return original(captured["params"]), captured["params"]


def pandora_moon_times(model, params, t0):
    """Pandora's moon: sky x zero crossings, first and last contact (moon centre within 1 + r_moon of the star's)."""
    grid = t0 + np.linspace(-6, 6, 240001)
    _, _, mx, my = [np.asarray(c, float) for c in model.coordinates(grid)]
    change = np.flatnonzero(np.sign(mx[:-1]) != np.sign(mx[1:]))
    crossings = grid[change] - mx[change] * (grid[change + 1] - grid[change]) / (mx[change + 1] - mx[change])
    on = np.flatnonzero(np.hypot(mx, my) < 1 + params.r_moon)
    return crossings - t0, grid[on[0]] - t0, grid[on[-1]] - t0


@pytest.mark.parametrize("retrograde", [False, True])
@pytest.mark.parametrize("fraction, limit", [(0.1, "prograde"), (0.8, "prograde"), (0.8, "retrograde")])
def test_moon_times_and_durations_follow_pandora(tmp_path, retrograde, fraction, limit):
    """A Jupiter at 218 d (Kepler-1514 b like): the moon crossings match Pandora's sky x to a second, the frozen
    model is off by hours; the contact-to-contact span matches Pandora's. A retrograde Pandora moon at alpha is
    the EMLS moon at alpha + pi, in both models."""
    emls = system(tmp_path, JUPITER, 11.2, 218.0)
    emls.bary_t0s = list(np.arange(6) * 218.0)
    mass = JUPITER * M_earth_to_M_sun
    period = fraction * emls.au_to_period(mass, emls.max_moon_semimajor_axis(
        emls.star_mass, mass, emls.planet_semimajor_axis, 0.0, retrograde=limit == "retrograde"))
    hypothesis = emls.search_input(period, 0.0, JUPITER, emls.max_moon_period(JUPITER), 0.0)
    tau = emls.compute_moon_ts(0.0, hypothesis.half_moon_orbit_transit_duration, hypothesis.half_moon_transit_duration)
    half = hypothesis.half_moon_transit_duration
    for alpha in (1.0, 4.0):
        model, params = pandora_model(emls, period, alpha, retrograde)
        model_alpha = alpha + np.pi if retrograde else alpha
        emls.moon_motion = True
        crossing, centre, scale = emls.moon_crossing_offsets(period, model_alpha, tau, half, emls.bary_t0s)
        emls.moon_motion = False
        frozen, _, _ = emls.moon_crossing_offsets(period, model_alpha, tau, half, emls.bary_t0s)
        frozen_errors = []
        for index, t0 in enumerate(emls.bary_t0s):
            crossings, first, last = pandora_moon_times(model, params, t0)
            truth = crossings[np.argmin(np.abs(crossings - crossing[index]))]
            assert crossing[index] == pytest.approx(truth, abs=2 / 86400)
            frozen_errors.append(abs(frozen[index] - truth))
            assert last - first == pytest.approx(2 * half * scale[index], rel=2e-3)
            assert 0.5 * (first + last) == pytest.approx(centre[index], abs=2e-3 * half)
        assert max(frozen_errors) > 0.25 / 24


def test_retrograde_pandora_moon_is_the_prograde_one_half_an_orbit_on(tmp_path):
    """The orbit sense is not in the sky x: Pandora's retrograde moon at alpha moves as its prograde one at
    alpha + pi at every time, so its transit times and durations are the same, also with moon_motion."""
    emls = system(tmp_path, JUPITER, 11.2, 218.0)
    emls.bary_t0s = list(np.arange(3) * 218.0)
    grid = np.concatenate([t0 + np.linspace(-3, 3, 6001) for t0 in emls.bary_t0s])
    for alpha in (0.7, 2.0, 4.0):
        prograde, _ = pandora_model(emls, 20.0, alpha, False)
        retrograde, _ = pandora_model(emls, 20.0, alpha - np.pi, True)
        p = [np.asarray(c) for c in prograde.coordinates(grid)]
        r = [np.asarray(c) for c in retrograde.coordinates(grid)]
        assert np.max(np.abs((p[2] - p[0]) - (r[2] - r[0]))) < 1e-9
        # Pandora's retrograde orbit mirrors the inclination: the moon's sky y differs by its tilt only.
        assert np.max(np.abs((p[3] - p[1]) - (r[3] - r[1]))) < 0.01


def test_the_found_sense_follows_the_stable_limits(tmp_path):
    emls = system(tmp_path, JUPITER, 11.2, 218.0)
    mass = JUPITER * M_earth_to_M_sun
    prograde = emls.au_to_period(mass, emls.max_moon_semimajor_axis(emls.star_mass, mass, emls.planet_semimajor_axis,
                                                                    0.0, retrograde=False))
    assert emls.allowed_senses(0.99 * prograde) == "prograde or retrograde"
    assert emls.allowed_senses(1.01 * prograde) == "retrograde"


# Outputs of the frozen paper code (tag emls-paper-v2, dffd715) for `small_search`, exact reprs.
FROZEN_V2 = {
    (1.5, 1.0): {"max_snr": "35.593518193439444", "recovered_period": "1.758796329930738",
                 "recovered_alpha": "0.7932917085381131", "injection_timing_error": "0.014412013294310078",
                 "recovered_t0": "19.93894327461678",
                 "snr_matrix_sha": "417d5c70e7ab40bea79cc2e6c36391ec8415ac308218874b4653c64e7edc78e6"},
    (3.0, 4.0): {"max_snr": "58.14939940877623", "recovered_period": "2.6053248019880466",
                 "recovered_alpha": "3.7699111843077513", "injection_timing_error": "0.008694545941693832",
                 "recovered_t0": "19.98680661818596",
                 "snr_matrix_sha": "089224feabee20d00c6c9113f71096a65997d8840f60d462f8c713f4420e1ce6"},
}


def small_search(tmp_path, moon_period, alpha, **kwargs):
    """The audit planet (P = 20 d, 6 epochs, 1000 hypotheses) with a 3 R_earth Pandora moon, searched."""
    t0s, time, flux, flux_err, duration = light_curve()
    emls = ExoMoonLeastSquares(str(tmp_path), 1, 1.0, 1.0, LD, PLANET_RADIUS, 0.5, 300.0, PERIOD, 0.0, duration, SMA,
                               89.9, 0.5, 0.0, 0.0, 90.0, 0.0, 1.0, 4.0, t0s, time, flux, flux_err, 5.5,
                               period_grid_size=40, radius_grid_size=4, **kwargs)
    emls.keep_report_data = True
    emls.search_run(inject_params={"moon_radius": 3.0, "moon_period": moon_period, "initial_alpha": alpha,
                                   "moon_mass": 1.0})
    return emls


@pytest.mark.parametrize("moon_period, alpha", list(FROZEN_V2))
def test_moon_motion_off_is_the_frozen_paper_code(tmp_path, moon_period, alpha):
    emls = small_search(tmp_path, moon_period, alpha, moon_motion=False)
    frozen = FROZEN_V2[(moon_period, alpha)]
    assert repr(emls.max_snr) == frozen["max_snr"]
    assert repr(emls.recovered_period) == frozen["recovered_period"]
    assert repr(emls.recovered_alpha) == frozen["recovered_alpha"]
    assert repr(emls.injection_timing_error) == frozen["injection_timing_error"]
    assert repr(float(emls.recovered_t0s[1])) == frozen["recovered_t0"]
    matrix = np.ascontiguousarray(emls.report_state["snr_matrix"])
    assert hashlib.sha256(matrix.tobytes()).hexdigest() == frozen["snr_matrix_sha"]
    assert emls.moon_crossings is None and emls.report_state["moon_motion"] is False


def test_moon_motion_on_moves_the_moon_and_scores_the_injection_higher(tmp_path):
    """The same injection with the moon moving: a higher SNR and a smaller timing error than the frozen code."""
    emls = small_search(tmp_path, 1.5, 1.0)
    assert emls.moon_motion
    frozen = FROZEN_V2[(1.5, 1.0)]
    assert emls.max_snr > float(frozen["max_snr"])
    assert emls.injection_timing_error < float(frozen["injection_timing_error"])
    assert len(emls.moon_crossings) == len(emls.bary_t0s) == len(emls.moon_duration_scales)
    assert emls.recovered_t0s[1] == pytest.approx(emls.bary_t0s[1] + emls.moon_crossings[1], abs=1e-12)
    assert emls.recovered_sense == "prograde or retrograde" and emls.injection_sense_match
