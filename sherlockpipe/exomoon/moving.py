"""Moving-moon search: the moon followed point by point through each transit, with the planet barycentre wobble.

EMLS searches for a moon by fitting, for each hypothesis (moon period P, phase alpha), a moon model that follows the
moon through every transit, together with the planet. There is no fold: the moon dip has a different time, duration
and depth in each transit, but one amplitude, the same moon in every epoch.

The planet of each epoch sits at its fitted mid-time (`moving_centres`: bary_t0s + ttvs, in the frame of the curve
before the planet subtraction), so a timing variation from another planet cannot make a moon. The moon is placed from
that planet: its sky position along the transit chord is x = v_p ((t - T_e) - tau cos(alpha + s (phi_e + omega (t -
T_e)))), relative to the star centre in stellar radii, at the planet's impact parameter, with

- T_e the planet mid-time of the epoch and phi_e = 2 pi ((T_e - t0) mod P) / P the moon phase at that time: the moon
  keeps its own clock in real time, so a planet that arrives late by a timing variation finds its moon further along
  its orbit (2026-12-09; before, the phase came from the linear ephemeris, which moved the moon's clock with the
  planet);
- tau = a_m / v_p the largest moon offset in time (`moving_taus`), v_p the planet speed across the star
  (`planet_speed`, from the transit duration and impact, so it holds for an eccentric planet), the same speed for the
  moon offset and the planet motion (2026-12-09; before, the moon moved at the circular-orbit speed 2 pi a / P and
  crossed at the circular impact a cos i), and s = +1 prograde or -1 retrograde.

Two columns per hypothesis:

- moon: the small-body occultation of the quadratic limb-darkened star at the moon's distance from the star centre,
  averaged over the exposure of each point (`MOVING_EXPOSURE_STEP`); amplitude (R_m / R_*)^2;
- wobble: the planet displaced opposite the moon, F(t + q tau c(t)) - F(t), linearised as -dF/dt0 q tau c(t), with
  c(t) = cos(alpha + s phi(t)); amplitude q = M_m / M_p. The planet sits at its measured mid-time, which a moon dip
  near the transit pulls; this column, tied to the moon phase, takes that pull back. (2026-12-09 stepwise benchmark:
  the column of the change during the transit only, cos(alpha + s phi(t)) - cos(alpha + s phi_e), lowered the
  injected-moon SNR by 5-20 % with the nulls unchanged and was dropped.)

Both amplitudes are fitted by weighted least squares together with the planet freedoms, which are projected out: a
depth correction per epoch, and a flux offset, mid-time, duration, impact parameter (b^2) and limb darkening (u1, u2)
correction shared by all epochs (the shape columns, 2026-12-09: the null searches inject the exact planet model, so
without them a planet-shape mismatch of the real data could pass into the moon column, the KOI-189 lesson of the
template search). The amplitudes stay within 0 <= (R_m/R_*)^2 <= (R_max/R_*)^2 and 0 <= q <= min(q_max, q_per
(R_m/R_*)^3), q_max the forecast mass of the largest searched moon (Chen & Kipping, capped at the largest moon density)
over the planet mass and q_per (R_m/R_*)^3 the mass of a moon of that radius at the largest moon density, so a wobble
needs a moon dip of a matching size. The planet shift q tau is further capped by what the measured planet mid-times
allow (`MOVING_WOBBLE`, default 'scatter'): twice the larger of their scatter about their mean and their median
precision (no cap with fewer than two measured mid-times). With two transits the mid-times always fit a linear
ephemeris, so the cap is all that checks the shift (2026-12-10: Kepler-1708 b, FAP 0.028 with the wobble, 0.060
without; kept, as the benchmark does not tell them apart). Without that cap the wobble could shift the planet far
beyond its measured timing and draw model fluxes above the baseline at the planet ingress and egress (2026-12-10:
KOI-119.02 at the q upper bound, Kepler-1708 b shifted 9 min with mid-times scattering 1.4 min; the cap left the
benchmark detections, placements and false alarms unchanged). `_bounded_best` finds the exact maximum over that region.

The statistic is the square root of the chi-squared gain over the planet freedoms alone (the error bars rescaled to the
robust scatter of the data, so their scale does not matter), divided by the red-noise factor beta: with one column
it is the fitted amplitude over its error, a matched filter in which every epoch weighs
by the moon signal it holds. Its false-alarm probability comes from the same search on pseudo-epochs of the light
curve (`nulls`). The orbital senses searched are moving_senses (default prograde only): in this projected model the
retrograde sense at phase alpha is the prograde one at -alpha at every time, so a second sense repeats every hypothesis
(2026-12-08: gains equal to 1e-13 on PLATO curves). Mutual planet-moon events are not modelled.

Planet-timing check (`moving_timing_check`): the moon is chosen by the photometry alone; afterwards the hypothesis found
predicts the per-epoch planet offsets, and their match with the measured mid-times, ranked against random hypotheses on
the same times, is joined with the photometric false-alarm probability (`combined_false_alarm`).

The period grid keeps the moon phase at the last epoch within one phase step of every hypothesis between neighbours:
P_{k+1} = P_k (1 + P_k / (N T)), T the epoch baseline, with N phases per period (`moving_phase_count`).
"""
import copy
import logging
import multiprocessing
import tempfile
from multiprocessing import Pool

import numpy as np
from scipy import stats

from sherlockpipe.exomoon.constants import M_earth_to_M_sun, R_earth_to_R_sun
from sherlockpipe.exomoon.orbits import forecast_moon_mass
from sherlockpipe.threads import one_blas_thread_per_worker


try:
    from numba import njit
except ImportError:  # the pure numpy path is used
    njit = None

MAX_SUBSAMPLES = 8          # most exposure subsamples of the moon dip per point
_CURVE_SAMPLES = 24         # samples of the q = q_per a^1.5 boundary before the golden-section refinement
_GOLDEN_STEPS = 40


def _gain2(a, q, m00, m11, m01, v0, v1):
    """Chi-squared gain of amplitudes (a, q) for the projected normal equations."""
    return 2 * (a * v0 + q * v1) - (a * a * m00 + 2 * a * q * m01 + q * q * m11)


def _bounded_best(m00, m11, m01, v0, v1, a_max, q_max, q_per):
    """Best (gain, a, q) over 0 <= a <= a_max, 0 <= q <= min(q_max, q_per a^1.5).

    The gain is a concave quadratic, so its maximum over this region (not convex: it lies below a convex curve) is the
    unconstrained optimum when that is inside, or on the boundary: the edges q = 0, a = a_max and q = q_max, solved
    exactly, and the curve q = q_per a^1.5, a one-dimensional problem sampled and refined by golden section. The gain
    of the region's corner (0, 0) is 0, so the result is never negative. (Before 2026-12-09 a heuristic clipping
    returned 0 in about 5 % of cases with a positive optimum.)"""
    best_g, best_a, best_q = 0.0, 0.0, 0.0
    if not (a_max > 0):
        return best_g, best_a, best_q
    det = m00 * m11 - m01 * m01
    if det > 0:
        a = (v0 * m11 - v1 * m01) / det
        q = (v1 * m00 - v0 * m01) / det
        if 0.0 <= a <= a_max and q >= 0.0 and q <= min(q_max, q_per * a ** 1.5):
            g = _gain2(a, q, m00, m11, m01, v0, v1)
            if g > best_g:
                best_g, best_a, best_q = g, a, q
    # edge q = 0
    if m00 > 0:
        a = min(max(v0 / m00, 0.0), a_max)
    else:
        a = a_max if v0 > 0 else 0.0
    g = _gain2(a, 0.0, m00, m11, m01, v0, v1)
    if g > best_g:
        best_g, best_a, best_q = g, a, 0.0
    # edge a = a_max
    cap = min(q_max, q_per * a_max ** 1.5)
    if cap > 0:
        slope = v1 - m01 * a_max
        if m11 > 0:
            q = min(max(slope / m11, 0.0), cap)
        else:
            q = cap if slope > 0 else 0.0
        g = _gain2(a_max, q, m00, m11, m01, v0, v1)
        if g > best_g:
            best_g, best_a, best_q = g, a_max, q
    if not (q_per > 0 and q_max > 0):
        return best_g, best_a, best_q
    a_c = (q_max / q_per) ** (2.0 / 3.0)
    # edge q = q_max, a in [a_c, a_max]
    if a_c < a_max:
        if m00 > 0:
            a = min(max((v0 - m01 * q_max) / m00, a_c), a_max)
        else:
            a = a_max if v0 - m01 * q_max > 0 else a_c
        g = _gain2(a, q_max, m00, m11, m01, v0, v1)
        if g > best_g:
            best_g, best_a, best_q = g, a, q_max
    # curve q = q_per a^1.5, a in [0, min(a_c, a_max)]
    a_hi = min(a_c, a_max)
    k_best, h_best = 0, -1e300
    for k in range(_CURVE_SAMPLES + 1):
        a = a_hi * k / _CURVE_SAMPLES
        h = _gain2(a, q_per * a ** 1.5, m00, m11, m01, v0, v1)
        if h > h_best:
            k_best, h_best = k, h
    lo = a_hi * max(k_best - 1, 0) / _CURVE_SAMPLES
    hi = a_hi * min(k_best + 1, _CURVE_SAMPLES) / _CURVE_SAMPLES
    ratio = 0.6180339887498949
    x1 = hi - ratio * (hi - lo)
    x2 = lo + ratio * (hi - lo)
    h1 = _gain2(x1, q_per * x1 ** 1.5, m00, m11, m01, v0, v1)
    h2 = _gain2(x2, q_per * x2 ** 1.5, m00, m11, m01, v0, v1)
    for _ in range(_GOLDEN_STEPS):
        if h1 < h2:
            lo, x1, h1 = x1, x2, h2
            x2 = lo + ratio * (hi - lo)
            h2 = _gain2(x2, q_per * x2 ** 1.5, m00, m11, m01, v0, v1)
        else:
            hi, x2, h2 = x2, x1, h1
            x1 = hi - ratio * (hi - lo)
            h1 = _gain2(x1, q_per * x1 ** 1.5, m00, m11, m01, v0, v1)
    for a, h in ((x1, h1), (x2, h2), (a_hi * k_best / _CURVE_SAMPLES, h_best)):
        if h > best_g:
            best_g, best_a, best_q = h, a, q_per * a ** 1.5
    return best_g, best_a, best_q


def _grid_periods(min_period, max_period, baseline, max_step, phases, max_phases, tau_widest, duration):
    """The period loop of `moving_grid`, with the phase count of `moving_phase_need` (tau_widest 0: fixed phases)."""
    periods, size = np.empty(1024), 0
    period = min_period
    while period <= max_period:
        if size == len(periods):
            periods = np.append(periods, np.empty(size))
        periods[size] = period
        size += 1
        count = phases
        if tau_widest > 0:
            need = 8 * np.pi * (tau_widest * (period / max_period) ** (2 / 3)) / duration
            count = int(min(max(2 ** np.ceil(np.log2(max(need, 1.0))), phases), max_phases))
        step = period / (count * baseline) if baseline > 0 else max_step
        period *= 1 + min(step, max_step)
    return periods[:size].copy()


def _scan_kernel(periods, taus, cos_alpha, sin_alpha, epochs, planet_t0, epoch_of, dt, expo, nsub, w, r, shared,
                 local, t0col, speed, impact, u1, u2, i_norm, a_max, q_max, q_per, sense, s_inv, b_mat, d_inv,
                 inv_right, shift_max=np.inf):
    """For every period, the best phase: (gain, alpha index, a, q) arrays. Same model as `moving_scan_periods_numpy`.

    The planet design is shared columns (n, n_s) plus n_l per-epoch columns (local, (n, n_l)): column n_s + n_l e + l
    of point i is local[i, l] if the point belongs to epoch e, else 0. Its normal matrix N = [[A, B], [B^T, D]] has D
    block diagonal (one n_l x n_l block D_e per epoch), so x^T N^-1 y = t_x^T S^-1 t_y + sum_e x_e^T D_e^-1 y_e with
    t_x = x_s - B D^-1 x_l and S = A - B D^-1 B^T (s_inv, b_mat = B D^-1, d_inv = the flattened D_e^-1;
    `moving_schur`), and inv_right = N^-1 right. sense is +1 (prograde) or -1 (retrograde).

    The wobble sums come from phase-free moments of the planet-transit points (the wobble is linear in the cosine and
    sine of the phase), and the moon-dip sums only from the points the moon can cover: a point farther than tau +
    1 / speed + half its exposure from the planet centre holds no moon at any phase."""
    n_p, n_a, n = len(periods), len(cos_alpha), len(dt)
    n_e = len(epochs)
    n_s = shared.shape[1]
    n_l = local.shape[1]
    n_c = n_s + n_e * n_l
    out_gain = np.zeros(n_p)
    out_alpha = np.zeros(n_p, dtype=np.int64)
    out_a = np.zeros(n_p)
    out_q = np.zeros(n_p)
    smm = np.zeros(n_a); sww = np.zeros(n_a); smw = np.zeros(n_a); smr = np.zeros(n_a); swr = np.zeros(n_a)
    smd = np.zeros((n_a, n_c)); swd = np.zeros((n_a, n_c))
    ce_arr = np.zeros(n_e); se_arr = np.zeros(n_e)
    two_pi = 2 * np.pi
    b2 = impact * impact
    reach = 1.0 / speed if speed > 0 else np.inf
    tx_m = np.zeros(n_s); tx_w = np.zeros(n_s); sx_m = np.zeros(n_s); sx_w = np.zeros(n_s)
    wcd = np.zeros(n_c); wsd = np.zeros(n_c)
    sub_c = np.zeros(MAX_SUBSAMPLES); sub_s = np.zeros(MAX_SUBSAMPLES); sub_d = np.zeros(MAX_SUBSAMPLES)
    for k in range(n_p):
        period, tau = periods[k], taus[k]
        omega = two_pi / period
        for e in range(n_e):
            theta_e = sense * (((epochs[e] - planet_t0) % period) / period * two_pi)
            ce_arr[e] = np.cos(theta_e)
            se_arr[e] = np.sin(theta_e)
        smm[:] = 0.0; sww[:] = 0.0; smw[:] = 0.0; smr[:] = 0.0; swr[:] = 0.0; smd[:, :] = 0.0; swd[:, :] = 0.0
        # Wobble sums: wob = -t0col tau (c0 cos(alpha) - s0 sin(alpha)) with c0 = cos(theta), s0 = sin(theta), linear in
        # the phase's cosine and sine (t0col = dF/dt0, so the planet moved by -q tau c is F(t + q tau c) - F(t)).
        wcc = 0.0; wss = 0.0; wcs = 0.0; wcr = 0.0; wsr = 0.0
        wcd[:] = 0.0; wsd[:] = 0.0
        for i in range(n):
            ti = t0col[i]
            if ti == 0.0:
                continue
            e = epoch_of[i]
            theta = sense * omega * dt[i]
            ct, st = np.cos(theta), np.sin(theta)
            c_full = ce_arr[e] * ct - se_arr[e] * st
            s_full = se_arr[e] * ct + ce_arr[e] * st
            c0 = c_full
            s0 = s_full
            a2 = w[i] * ti * ti
            wcc += a2 * c0 * c0; wss += a2 * s0 * s0; wcs += a2 * c0 * s0
            b1 = w[i] * ti
            bc, bs = b1 * c0, b1 * s0
            wcr += bc * r[i]; wsr += bs * r[i]
            for col in range(n_s):
                wcd[col] += bc * shared[i, col]
                wsd[col] += bs * shared[i, col]
            for l in range(n_l):
                wcd[n_s + n_l * e + l] += bc * local[i, l]
                wsd[n_s + n_l * e + l] += bs * local[i, l]
        for j in range(n_a):
            ca, sa = cos_alpha[j], sin_alpha[j]
            sww[j] = tau * tau * (ca * ca * wcc + sa * sa * wss - 2 * ca * sa * wcs)
            swr[j] = -tau * (ca * wcr - sa * wsr)
            for col in range(n_c):
                swd[j, col] = -tau * (ca * wcd[col] - sa * wsd[col])
        # Moon-dip sums, averaged over the exposure subsamples of each point.
        for i in range(n):
            di = dt[i]
            half = 0.5 * expo[i]
            if abs(di) - tau - half >= reach:
                continue
            e = epoch_of[i]
            ns = nsub[i]
            for s in range(ns):
                d = di + expo[i] * ((s + 0.5) / ns - 0.5) if ns > 1 else di
                theta = sense * omega * d
                ct, st = np.cos(theta), np.sin(theta)
                sub_c[s] = ce_arr[e] * ct - se_arr[e] * st
                sub_s[s] = se_arr[e] * ct + ce_arr[e] * st
                sub_d[s] = d
            theta = sense * omega * di
            ct, st = np.cos(theta), np.sin(theta)
            cc = ce_arr[e] * ct - se_arr[e] * st
            sc = se_arr[e] * ct + ce_arr[e] * st
            wi, ri, ti = w[i], r[i], t0col[i]
            for j in range(n_a):
                ca, sa = cos_alpha[j], sin_alpha[j]
                m = 0.0
                for s in range(ns):
                    c = sub_c[s] * ca - sub_s[s] * sa
                    x = speed * (sub_d[s] - tau * c)
                    r2 = x * x + b2
                    if r2 < 1.0:
                        mu = np.sqrt(1.0 - r2)
                        m -= (1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2) / i_norm
                if m == 0.0:
                    continue
                m /= ns
                wm = wi * m
                c_wob = cc * ca - sc * sa
                smm[j] += wm * m; smr[j] += wm * ri; smw[j] -= wm * ti * tau * c_wob
                for col in range(n_s):
                    smd[j, col] += wm * shared[i, col]
                for l in range(n_l):
                    smd[j, n_s + n_l * e + l] += wm * local[i, l]
        best = -1.0
        for j in range(n_a):
            m00, m11, m01, v0, v1 = smm[j], sww[j], smw[j], smr[j], swr[j]
            for p1 in range(n_c):
                v0 -= smd[j, p1] * inv_right[p1]
                v1 -= swd[j, p1] * inv_right[p1]
            for a1 in range(n_s):
                tm, tw = smd[j, a1], swd[j, a1]
                for c in range(n_e * n_l):
                    tm -= b_mat[a1, c] * smd[j, n_s + c]
                    tw -= b_mat[a1, c] * swd[j, n_s + c]
                tx_m[a1], tx_w[a1] = tm, tw
            for a1 in range(n_s):
                sm, sw = 0.0, 0.0
                for a2 in range(n_s):
                    sm += s_inv[a1, a2] * tx_m[a2]
                    sw += s_inv[a1, a2] * tx_w[a2]
                sx_m[a1], sx_w[a1] = sm, sw
            for a1 in range(n_s):
                m00 -= tx_m[a1] * sx_m[a1]
                m11 -= tx_w[a1] * sx_w[a1]
                m01 -= tx_m[a1] * sx_w[a1]
            for e in range(n_e):
                base = n_s + n_l * e
                for l1 in range(n_l):
                    xm1, xw1 = smd[j, base + l1], swd[j, base + l1]
                    for l2 in range(n_l):
                        dv = d_inv[e, n_l * l1 + l2]
                        xm2, xw2 = smd[j, base + l2], swd[j, base + l2]
                        m00 -= xm1 * dv * xm2
                        m11 -= xw1 * dv * xw2
                        m01 -= xm1 * dv * xw2
            g, amp_a, amp_q = _bounded_best(m00, m11, m01, v0, v1, a_max, min(q_max, shift_max / tau) if tau > 0 else q_max,
                                            q_per)
            if g > best:
                best = g
                out_gain[k], out_alpha[k], out_a[k], out_q[k] = g, j, amp_a, amp_q
    return out_gain, out_alpha, out_a, out_q


if njit is not None:
    _gain2 = njit(cache=True)(_gain2)
    _bounded_best = njit(cache=True)(_bounded_best)
    _grid_periods = njit(cache=True)(_grid_periods)
    _scan_kernel = njit(cache=True, fastmath=True)(_scan_kernel)


_MOVING_WORKER = None
_TAU_CACHE = {}  # per process: the moon offsets tau of a period grid, the same for every null of a target


def _set_moving_worker(search, prep):
    global _MOVING_WORKER
    one_blas_thread_per_worker()
    _MOVING_WORKER = (search, prep)


def _moving_chunk(periods):
    search, prep = _MOVING_WORKER
    return search.moving_period_scan(prep, periods)


class MovingMoonSearch:
    """Moving-moon search mixed into ExoMoonLeastSquares (see the module docstring)."""

    MOVING_MAX_STEP = 0.01      # largest relative period step
    MOVING_DERIVATIVE_STEP = 1e-4  # days, numerical mid-time derivative of the planet model
    MOVING_SCALE_STEP = 0.01    # relative radius / semi-major axis step of the depth / duration columns
    MOVING_IMPACT_STEP = 0.01   # b^2 step of the impact column
    MOVING_WOBBLE = "scatter"  # wobble bound: scatter (shift <= 2 max(measured mid-time scatter, precision), default),
    #                           free (q bounds only), timing (shift <= median timing precision), off (no wobble)
    MOVING_LD_STEP = 0.01       # limb-darkening step of the u1, u2 columns (the flux is linear in them)
    # Gaussian prior (soft brake) on the shared shape corrections of the planet, in their physical units: a/R* fraction,
    # b^2 and the limb-darkening coefficients. None turns it off. The columns are first-order corrections; without a
    # prior the fit could move b^2 by 0.2 and a/R* by 11 % so that a moon inside the transit took part of the depth
    # (Kepler-1519 b and moonless synthetic planets of its shape, 2026-12-12).
    MOVING_SHAPE_SIGMA = None   # e.g. {"duration": 0.05, "impact_squared": 0.05, "u1": 0.1, "u2": 0.1}
    # Gaussian prior (soft brake) on the per-epoch depth corrections, centred on the fold depth, with the width of the
    # epoch-to-epoch scatter of the depths the planet-only fit measures, or their median error if larger. Without it a
    # moon inside every transit could replace part of the planet depth: moonless synthetic planets of Kepler-1519 b got
    # an in-transit moon at SNR 4.4 that the prior removes (benchmark: Kepler 28/21 against 27/20, PLATO 26/19/7
    # against 28/20/8, synthetic false alarms unchanged; 2026-12-12).
    MOVING_DEPTH_PRIOR = True
    # Per-epoch baseline of the joint fit: 'offset_slope' (default) gives every epoch its own flux offset and slope
    # within the moon window, 'offset' the offset only, 'none' one offset shared by all epochs. On active stars the
    # detrending, which masks the moon windows, leaves per-epoch baselines of thousands of ppm (Kepler-289 c: 1000-3500
    # ppm, one epoch -10500 ppm); with one shared offset the depth corrections and the moon took them (2026-12-12).
    MOVING_EPOCH_BASELINE = "offset_slope"
    MOVING_EXPOSURE_STEP = 10 / 1440  # days: one moon-dip subsample per this much exposure (at most MAX_SUBSAMPLES)
    MOVING_TIMING_MIN_EPOCHS = 5   # fewest measured mid-times for the planet-timing check

    def moving_epochs(self):
        """Linear-ephemeris epochs of the searched transits (epoch numbers and the period grid baseline)."""
        numbers = np.round((np.asarray(self.bary_t0s, dtype=float) - self.planet_t0) / self.planet_period)
        return self.planet_t0 + numbers * self.planet_period

    def moving_centres(self):
        """The planet mid-time of every searched epoch, in the frame of the curve before the planet subtraction.

        The fitted mid-times bary_t0s + ttvs (not `planet_mid_times`, which removes the shift `move_to_barycentre_frame`
        gives the subtracted curve, and so returns the linear ephemeris whenever a timing model is fitted: 2026-12-05,
        companion timing variations of 30-240 min then made false moons of SNR 14-38). The linear epochs when the
        planet stage gave no timing."""
        bary = np.asarray(self.bary_t0s, dtype=float)
        ttvs = np.asarray(getattr(self, "ttvs", []) or [], dtype=float)
        if len(ttvs) == len(bary) and len(bary) and np.all(np.isfinite(ttvs)):
            return bary + ttvs
        return self.moving_epochs()

    def moving_planet_geometry(self, params):
        """(speed in stellar radii per day, impact parameter) of the planet at mid-transit, the moon's frame.

        Both come from the planet model the search subtracts (`null_planet_params`, the fold fit), so the moon crosses
        the star along the same chord, at the same speed, as the planet in the data: the impact parameter at
        conjunction with e and w, and the speed 2 sqrt((1 + k)^2 - b^2) / T14 with T14 that model's duration (with e and
        w). (2026-12-09: the speed came from the catalog duration and impact, `planet_speed`, while the impact came from
        the fold fit; on Kepler-1808 b, catalog b 0.01 against fitted 0.74, the model moon crossed 1.5 times too fast
        for its chord.) Without a chord the speed falls back to `planet_speed`."""
        ecc, w = float(params.ecc or 0.0), float(params.w or 0.0)
        impact = abs(float(self.impact_parameter(params.a, params.inc, ecc, w)))
        k = float(params.rp)
        chord_sq = (1 + k) ** 2 - impact ** 2
        a_sin_i = float(params.a) * np.sin(np.deg2rad(float(params.inc)))
        factor = np.sqrt(1 - ecc ** 2) / (1 + ecc * np.sin(np.deg2rad(w)))
        if chord_sq > 0 and a_sin_i > np.sqrt(chord_sq):
            duration = float(params.per) / np.pi * np.arcsin(np.sqrt(chord_sq) / a_sin_i) * factor
            if duration > 0:
                return 2 * np.sqrt(chord_sq) / duration, impact
        return float(self.planet_speed()) / float(self.star_radius), impact

    def moving_prepare(self, time, flux, flux_err):
        """Return the residual curve, the planet design and its normal equations, or None.

        time, flux and flux_err are the detrended curve before the planet subtraction."""
        if flux_err is None:
            return None
        time, flux, flux_err = (np.asarray(a, dtype=float) for a in (time, flux, flux_err))
        centres = self.moving_centres()
        planet_mass = float(np.max(self.planet_mass_grid))
        max_period = self.max_moon_period(planet_mass)
        min_period = self.compute_min_moon_period(self.max_moon_density, planet_mass, self.planet_radius,
                                                  self.max_radius)
        logging.info("Minimum moon period: %s d (largest of Roche limit and planet contact)", min_period)
        a_max = self.max_moon_semimajor_axis(self.star_mass, planet_mass * M_earth_to_M_sun,
                                             self.planet_semimajor_axis, self.planet_ecc,
                                             retrograde=self.search_retrograde)
        hill = self.compute_hill_radius(self.star_mass, planet_mass * M_earth_to_M_sun, self.planet_semimajor_axis)
        logging.info("Outer moon limit: a = %.3f r_H (Domingos et al. 2006, %s, e_p = %.2f), P = %.4f d",
                     a_max / hill, "retrograde" if self.search_retrograde else "prograde", self.planet_ecc, max_period)
        widest = self.search_input(max_period, 0.0, self.planet_mass, max_period, self.planet_impact_param)
        tau_max = self.compute_moon_ts(0.0, widest.half_moon_orbit_transit_duration, widest.half_moon_transit_duration)
        params = self.null_planet_params()
        speed, impact = self.moving_planet_geometry(params)
        # The moon offsets in time tau = a_m / v keep `planet_speed` (the input transit duration and impact), the speed
        # that turns a moon separation into the observed time offset. Rescaled to the fitted model speed (2026-12-09
        # stepwise benchmark), the impact-duration degeneracy of the fold fit moved them and 5 of 20 PLATO moons got a
        # wrong period.
        reach = self.planet_duration / 2 + tau_max + widest.half_moon_transit_duration
        epoch_of = np.full(len(time), -1)
        dt = np.full(len(time), np.nan)
        for index, centre in enumerate(centres):
            near = np.abs(time - centre) < reach
            epoch_of[near] = index
            dt[near] = time[near] - centre
        usable = np.isfinite(flux) & np.isfinite(flux_err) & (flux_err > 0)
        keep = (epoch_of >= 0) & usable
        if np.count_nonzero(keep) < 10:
            return None
        time, flux, flux_err, epoch_of, dt = time[keep], flux[keep], flux_err[keep], epoch_of[keep], dt[keep]
        exposure = self.exposure_at(time)
        expo = np.zeros(len(time)) if exposure is None else np.broadcast_to(np.asarray(exposure, float),
                                                                            (len(time),)).copy()
        nsub = np.clip(np.ceil(expo / self.MOVING_EXPOSURE_STEP), 1, MAX_SUBSAMPLES).astype(np.int64)

        def planet(shift=0.0, rp_scale=1.0, a_scale=1.0, inc=None, u=None):
            p = self.null_planet_params()
            p.t0, p.rp, p.a = 0.0, p.rp * rp_scale, p.a * a_scale
            if inc is not None:
                p.inc = inc
            if u is not None:
                p.u = list(u)
            return self.transit_model(p, dt + shift, exposure).light_curve(p)

        model = planet()
        h = self.MOVING_DERIVATIVE_STEP
        t0_column = -(planet(h) - planet(-h)) / (2 * h)     # dF/dt0
        depth_column = planet(rp_scale=1 + self.MOVING_SCALE_STEP) - model
        duration_column = planet(a_scale=1 + self.MOVING_SCALE_STEP) - model
        columns = [np.ones_like(model), duration_column, t0_column]
        # Shape columns: b^2 (through the inclination at the same a, e, w) and the two limb-darkening coefficients.
        ecc, sin_w = params.ecc or 0.0, np.sin(np.deg2rad(params.w or 0.0))
        scale = params.a * (1 - ecc ** 2) / (1 + ecc * sin_w)   # b = scale cos(i)
        if scale > 0:
            impact_shifted = np.sqrt(impact ** 2 + self.MOVING_IMPACT_STEP)
            if impact_shifted / scale < 1:
                columns.append(planet(inc=np.rad2deg(np.arccos(impact_shifted / scale))) - model)
        u = list(params.u)
        columns.append(planet(u=[u[0] + self.MOVING_LD_STEP, u[1]]) - model)
        columns.append(planet(u=[u[0], u[1] + self.MOVING_LD_STEP]) - model)
        shared = np.column_stack(columns)
        baseline = getattr(self, "MOVING_EPOCH_BASELINE", "none") or "none"
        if baseline not in ("none", "offset", "offset_slope"):
            raise ValueError(f"MOVING_EPOCH_BASELINE must be none, offset or offset_slope, got {baseline!r}")
        local_columns = [depth_column]
        if baseline != "none":
            # The per-epoch offsets span the shared offset: its column is zeroed (coefficient 0) so the normal
            # matrix and its Schur complement stay well posed, with the same names and column count.
            shared[:, 0] = 0.0
            local_columns.append(np.ones_like(model))
            if baseline == "offset_slope":
                local_columns.append(dt.copy())
        local = np.column_stack(local_columns)
        n_l = local.shape[1]
        design = self.moving_dense_design(shared, local, epoch_of, len(centres))
        weights = 1.0 / flux_err ** 2
        residual = flux / model - 1.0
        # The weights are the error bars: the SNR is in their units, and the false-alarm probability, from nulls on the
        # same curve and errors, does not depend on their scale. (2026-12-09: a robust rescaling from the window
        # residuals let a deep moon inflate the scale and cut its own SNR by up to 2.7 times; from the data outside the
        # windows it still cost 8 % of the injected-moon SNR over the nulls in the stepwise benchmark; dropped.)
        prior = self.moving_shape_prior(shared.shape[1])
        normal = design.T @ (design * weights[:, None])
        normal[np.arange(len(prior)), np.arange(len(prior))] += prior
        right = design.T @ (weights * residual)
        depth_prior = np.zeros(len(centres))
        if getattr(self, "MOVING_DEPTH_PRIOR", False) and len(centres) > 1:
            free_inverse = np.linalg.pinv(normal)
            depths = (free_inverse @ right)[len(prior)::n_l]
            errors = np.sqrt(np.clip(np.diag(free_inverse)[len(prior)::n_l], 0, None))
            sigma = max(float(np.std(depths)), float(np.median(errors[errors > 0])) if np.any(errors > 0) else 0.0)
            if sigma > 0:
                depth_prior[:] = 1.0 / sigma ** 2
                rp2 = self.null_planet_params().rp ** 2
                logging.info("Depth prior on the per-epoch depth corrections: width %.0f ppm (scatter %.0f ppm, median "
                             "error %.0f ppm of the planet-only depths)", sigma * 2 * self.MOVING_SCALE_STEP * rp2 * 1e6,
                             np.std(depths) * 2 * self.MOVING_SCALE_STEP * rp2 * 1e6,
                             np.median(errors) * 2 * self.MOVING_SCALE_STEP * rp2 * 1e6)
            index = len(prior) + n_l * np.arange(len(centres))
            normal[index, index] += depth_prior
        normal_inverse = np.linalg.pinv(normal)
        k2_max = (self.max_radius * R_earth_to_R_sun / self.star_radius) ** 2
        moon_mass = forecast_moon_mass(self.max_radius, self.max_moon_density)
        q_max = (moon_mass if moon_mass is not None else 0.0) / self.planet_mass
        # q of a moon of (R_m/R_*)^2 = k2 at the largest moon density: q <= q_per_k15 * k2^1.5, so the wobble needs a
        # moon dip of a matching size (a timing variation from elsewhere cannot pass as a moon on its own).
        star_radius_m = self.star_radius * 6.957e8
        q_per_k15 = self.max_moon_density * 1000.0 * 4 / 3 * np.pi * star_radius_m ** 3 / (self.planet_mass * 5.9722e24)
        tau_widest = float(tau_max)
        shift_max = self.moving_wobble_shift_max()
        return {"epochs": np.asarray(centres, float),
                "linear_epochs": self.moving_epochs(),
                "tau_widest": tau_widest,
                "epoch_of": epoch_of, "dt": dt, "expo": expo, "nsub": nsub, "weights": weights, "residual": residual,
                "design": design, "shared": np.ascontiguousarray(shared), "local": np.ascontiguousarray(local),
                "normal_inverse": normal_inverse, "right": right, "t0_column": t0_column, "time": time,
                "planet_model": model, "shape_prior": prior, "depth_prior": depth_prior,
                "speed": speed, "impact": impact, "u": tuple(u), "k2_max": k2_max, "q_max": q_max,
                "q_per_k15": q_per_k15, "max_period": max_period, "shift_max": shift_max,
                "chi2_planet": float(np.sum(weights * residual ** 2) - right @ normal_inverse @ right)}

    @staticmethod
    def moving_dense_design(shared, local, epoch_of, n_epochs):
        """The full planet design: the shared columns, then n_local columns per epoch (0 off that epoch)."""
        n_l = local.shape[1]
        design = np.zeros((len(shared), shared.shape[1] + n_l * n_epochs))
        design[:, :shared.shape[1]] = shared
        rows = np.arange(len(shared))
        for j in range(n_l):
            design[rows, shared.shape[1] + n_l * epoch_of + j] = local[:, j]
        return design

    def moving_phase_count(self, tau):
        """Phases of the moving grid for a moon offset tau (days): moving_phases, raised (powers of 2, at most
        moving_max_phases) so that one phase step moves the moon by at most a quarter of the transit duration,
        2 pi tau / N <= T14 / 4, when moving_adaptive_phases is set."""
        return self.moving_phase_need(tau)[0]

    def moving_phase_need(self, tau):
        """(phases, capped): the phase count of `moving_phase_count` and whether moving_max_phases cut it."""
        base = int(self.moving_phases)
        shape = np.shape(tau)
        if not getattr(self, "moving_adaptive_phases", False) or self.planet_duration <= 0:
            return np.full(shape, base, dtype=np.int64), np.zeros(shape, dtype=bool)
        need = 8 * np.pi * np.asarray(tau, float) / float(self.planet_duration)
        count = 2 ** np.ceil(np.log2(np.maximum(need, 1.0)))
        cap = max(base, int(getattr(self, "moving_max_phases", 128)))
        return np.clip(count, base, cap).astype(np.int64), count > cap

    def moving_grid(self, max_period, tau_widest=None):
        """Return the moving-search periods from the shortest moon period to max_period, and the base phases.

        The period step is P / (N baseline), N the phase count of that period (moving_phase_count, with the moon
        offset scaled as tau ~ P^(2/3) from tau_widest at max_period), so the phase at the last epoch drifts by one
        phase step between neighbouring periods."""
        phases = int(self.moving_phases)
        min_period = self.compute_min_moon_period(self.max_moon_density, float(np.max(self.planet_mass_grid)),
                                                  self.planet_radius, self.max_radius)
        epochs = self.moving_epochs()
        baseline = float(epochs[-1] - epochs[0]) if len(epochs) > 1 else 0.0
        if njit is not None:
            adaptive = tau_widest is not None and getattr(self, "moving_adaptive_phases", False) \
                and self.planet_duration > 0
            grid = _grid_periods(float(min_period), float(max_period), baseline, float(self.MOVING_MAX_STEP), phases,
                                 max(phases, int(getattr(self, "moving_max_phases", 128))),
                                 float(tau_widest) if adaptive else 0.0, float(self.planet_duration or 0.0))
            return grid, np.linspace(0, 2 * np.pi, phases, endpoint=False)
        periods = []
        period = min_period
        while period <= max_period:
            periods.append(period)
            count = phases
            if tau_widest is not None:
                count = int(self.moving_phase_count(tau_widest * (period / max_period) ** (2 / 3)))
            step = period / (count * baseline) if baseline > 0 else self.MOVING_MAX_STEP
            period *= 1 + min(step, self.MOVING_MAX_STEP)
        return np.asarray(periods), np.linspace(0, 2 * np.pi, phases, endpoint=False)

    def moving_columns(self, prep, period, alphas, sense, tau):
        """Moon and wobble columns (rows: phases) of hypotheses at one period (numpy reference of the kernel)."""
        u1, u2 = prep["u"]
        i_norm = 1 - u1 / 3 - u2 / 6
        epoch_of, dt, expo, nsub = prep["epoch_of"], prep["dt"], prep["expo"], prep["nsub"]
        speed, impact = prep["speed"], prep["impact"]
        alphas = np.asarray(alphas, float)
        theta_e = sense * (((np.asarray(prep["epochs"], float) - self.planet_t0) % period) / period * 2 * np.pi)
        moon = np.zeros((len(alphas), len(dt)))
        for count in np.unique(nsub):
            points = np.flatnonzero(nsub == count)
            for s in range(int(count)):
                d = dt[points] + expo[points] * ((s + 0.5) / count - 0.5) if count > 1 else dt[points]
                phase = alphas[:, None] + theta_e[epoch_of[points]][None, :] + sense * 2 * np.pi * d[None, :] / period
                x = speed * (d[None, :] - tau * np.cos(phase))
                r2 = x * x + impact * impact
                mu = np.sqrt(np.clip(1 - r2, 0, 1))
                moon[:, points] += np.where(r2 < 1, -(1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) / i_norm, 0.0) / count
        phase = alphas[:, None] + theta_e[epoch_of][None, :] + sense * 2 * np.pi * dt[None, :] / period
        wobble = -prep["t0_column"][None, :] * tau * np.cos(phase)
        return moon, wobble

    def moving_wobble_shift_max(self):
        """Largest planet shift (d) the wobble may take, q tau <= shift_max: 2 max(scatter of the measured mid-times,
        their median precision) for MOVING_WOBBLE 'scatter' (the default), inf for 'free', 0 for 'off', and for 'timing' the
        median precision of the measured planet mid-times (the planet sits at its measured
        mid-time, so a larger shift would contradict that measurement; inf when no precision is measured)."""
        mode = getattr(self, "MOVING_WOBBLE", "scatter")
        if mode == "off":
            return 0.0
        if mode == "timing":
            precisions = [p for p in (getattr(self, "ttv_precisions", None) or []) if p is not None and np.isfinite(p)]
            return float(np.median(precisions)) if precisions else float("inf")
        if mode == "scatter":
            # what the measured mid-times allow: twice their scatter about the mean, or their median precision when
            # larger (the planet may sit on the linear ephemeris, so the wobble can be real, but not beyond that)
            offsets = [o for o in (getattr(self, "ttv_measured", None) or []) if o is not None and np.isfinite(o)]
            precisions = [p for p in (getattr(self, "ttv_precisions", None) or []) if p is not None and np.isfinite(p)]
            if len(offsets) < 2 or not precisions:
                return float("inf")
            return 2.0 * max(float(np.std(offsets)), float(np.median(precisions)))
        if mode != "free":
            raise ValueError(f"MOVING_WOBBLE must be 'free', 'timing', 'scatter' or 'off', got {mode!r}")
        return float("inf")

    @staticmethod
    def moving_q_cap(prep, tau):
        """q bound of a hypothesis of offset scale tau: min(q_max, shift_max / tau)."""
        shift = float(prep.get("shift_max", np.inf))
        q_max = float(prep["q_max"])
        return q_max if tau is None or not tau > 0 or not np.isfinite(shift / tau) else min(q_max, shift / tau)

    def moving_gain(self, prep, moon, wobble, tau=None):
        """Chi-squared gain of the moon and wobble columns (rows: hypotheses) within their bounds, and the amplitudes
        (dense projection on the planet design: the reference of the kernel's block projection)."""
        w, r, design, inv, right = prep["weights"], prep["residual"], prep["design"], prep["normal_inverse"], prep["right"]
        cross_moon = (moon * w) @ design
        cross_wob = (wobble * w) @ design
        m00 = np.sum(w * moon * moon, axis=1) - np.einsum("ij,jk,ik->i", cross_moon, inv, cross_moon)
        m11 = np.sum(w * wobble * wobble, axis=1) - np.einsum("ij,jk,ik->i", cross_wob, inv, cross_wob)
        m01 = np.sum(w * moon * wobble, axis=1) - np.einsum("ij,jk,ik->i", cross_moon, inv, cross_wob)
        v0 = (moon * w) @ r - cross_moon @ inv @ right
        v1 = (wobble * w) @ r - cross_wob @ inv @ right
        results = [_bounded_best(float(m00[i]), float(m11[i]), float(m01[i]), float(v0[i]), float(v1[i]),
                                 float(prep["k2_max"]), self.moving_q_cap(prep, tau), float(prep["q_per_k15"]))
                   for i in range(len(m00))]
        gains = np.array([max(res[0], 0.0) for res in results])
        amplitudes = np.array([[res[1], res[2]] for res in results]).reshape(len(results), 2)
        return gains, amplitudes

    def moving_senses(self):
        """The orbital senses searched: +1 prograde, -1 retrograde."""
        return tuple(int(s) for s in getattr(self, "moving_sense", (1,)))

    def moving_sense_periods(self, prep, periods, sense):
        """The periods searched in this sense. Both senses give the same positions at every epoch and differ only by
        the moon's own sky velocity during the transit, v_m / v_p = 2 pi tau / P; when the prograde sense is searched
        too, the retrograde one is skipped where that ratio is below moving_retro_min_speed (the two models agree)."""
        periods = np.asarray(periods, float)
        floor = float(getattr(self, "moving_retro_min_speed", 0.0) or 0.0)
        if sense > 0 or floor <= 0 or 1 not in self.moving_senses() or len(periods) == 0:
            return periods
        return periods[2 * np.pi * self.moving_taus(prep, periods) / periods >= floor]

    def moving_kernel_arrays(self, prep, periods, sense=1, phases=None, taus=None):
        """Per period: (gain, phase index, (R_m/R_*)^2, q) of the best phase, from the compiled kernel (or the GPU)."""
        alphas = np.linspace(0, 2 * np.pi, int(phases or self.moving_phases), endpoint=False)
        taus = self.moving_taus(prep, periods) if taus is None else np.asarray(taus, float)
        u1, u2 = prep["u"]
        schur = self.moving_schur(prep)
        if self.moving_use_gpu(prep):
            from sherlockpipe.exomoon import moving_gpu
            try:
                return moving_gpu.scan_kernel_gpu(
                    np.asarray(periods, float), taus, np.cos(alphas), np.sin(alphas),
                    np.asarray(prep["epochs"], float), float(self.planet_t0), prep["epoch_of"], prep["dt"],
                    prep["expo"], prep["nsub"], prep["weights"], prep["residual"], prep["shared"], prep["local"],
                    prep["t0_column"], float(prep["speed"]), float(prep["impact"]), float(u1), float(u2),
                    float(1 - u1 / 3 - u2 / 6), float(prep["k2_max"]), float(prep["q_max"]),
                    float(prep["q_per_k15"]), float(sense), schur[0], schur[1], schur[2], schur[3],
                    shift_max=float(prep.get("shift_max", np.inf)))
            except Exception as error:
                # A GPU error (for example a CUDA context that cannot be created while other processes start theirs,
                # seen under WSL with 8 searches at once) must not lose the search: this process continues on the
                # CPU kernel, which gives the same results.
                moving_gpu.disable(f"{type(error).__name__}: {error}")
                logging.warning("Moving scan on the GPU failed (%s); this process continues on the CPU", error)
        if getattr(self, "moving_fast", True):
            from sherlockpipe.exomoon import moving_rank_cpu
            return moving_rank_cpu.exact_scan(np.asarray(periods, float), taus, np.full(len(taus), len(alphas)),
                                              **self.moving_kernel_inputs(prep, sense))
        return _scan_kernel(
            np.asarray(periods, float), taus, np.cos(alphas), np.sin(alphas), np.asarray(prep["epochs"], float),
            float(self.planet_t0), np.asarray(prep["epoch_of"], np.int64), np.ascontiguousarray(prep["dt"]),
            np.ascontiguousarray(prep["expo"]), np.asarray(prep["nsub"], np.int64),
            np.ascontiguousarray(prep["weights"]), np.ascontiguousarray(prep["residual"]),
            np.ascontiguousarray(prep["shared"]), np.ascontiguousarray(prep["local"]),
            np.ascontiguousarray(prep["t0_column"]), float(prep["speed"]), float(prep["impact"]), float(u1),
            float(u2), float(1 - u1 / 3 - u2 / 6), float(prep["k2_max"]), float(prep["q_max"]),
            float(prep["q_per_k15"]), float(sense), *schur, float(prep.get("shift_max", np.inf)))

    def moving_kernel_inputs(self, prep, sense):
        """The prepared curve as the keyword arguments of the scans of `moving_rank_cpu`."""
        u1, u2 = prep["u"]
        s_inv, b_mat, d_inv, inv_right = self.moving_schur(prep)
        return dict(epochs=np.asarray(prep["epochs"], float), planet_t0=float(self.planet_t0),
                    epoch_of=prep["epoch_of"], dt=prep["dt"], expo=prep["expo"], nsub=prep["nsub"], w=prep["weights"],
                    r=prep["residual"], shared=prep["shared"], local=prep["local"], t0col=prep["t0_column"],
                    speed=float(prep["speed"]), impact=float(prep["impact"]), u1=float(u1), u2=float(u2),
                    i_norm=float(1 - u1 / 3 - u2 / 6), a_max=float(prep["k2_max"]), q_max=float(prep["q_max"]),
                    q_per=float(prep["q_per_k15"]), sense=float(sense), s_inv=s_inv, b_mat=b_mat, d_inv=d_inv,
                    inv_right=inv_right, shift_max=float(prep.get("shift_max", np.inf)))

    def moving_use_gpu(self, prep=None):
        """Whether the scan runs on the GPU (`moving_gpu`): moving_device 'gpu' or 'auto' and numba-cuda with a GPU.
        With 'gpu' and no usable GPU the CPU kernel runs and the reason is logged once."""
        device = getattr(self, "moving_device", "cpu")
        if device not in ("gpu", "auto"):
            return False
        from sherlockpipe.exomoon import moving_gpu
        if not moving_gpu.available():
            if device == "gpu" and not getattr(self, "_gpu_warned", False):
                self._gpu_warned = True
                logging.warning("moving_device='gpu' but %s: the moving search runs on the CPU",
                                moving_gpu.unavailable_reason())
            return False
        return True

    def moving_shape_prior(self, n_shared):
        """Prior precision added to the normal matrix for each shared column (offset, duration, t0, [b^2], u1, u2):
        (step / sigma)^2 for the shape columns of MOVING_SHAPE_SIGMA, 0 for the rest and with no prior."""
        sigma = getattr(self, "MOVING_SHAPE_SIGMA", None)
        names = ["offset", "duration", "t0"] + (["impact_squared"] if n_shared == 6 else []) + ["u1", "u2"]
        steps = {"duration": self.MOVING_SCALE_STEP, "impact_squared": self.MOVING_IMPACT_STEP,
                 "u1": self.MOVING_LD_STEP, "u2": self.MOVING_LD_STEP}
        prior = np.zeros(n_shared)
        if sigma:
            for j, name in enumerate(names):
                if name in sigma and sigma[name]:
                    prior[j] = (steps[name] / float(sigma[name])) ** 2
        return prior

    def moving_schur(self, prep):
        """(S^-1, B D^-1, D^-1, N^-1 right) of the planet design N = [[A, B], [B^T, D]] (shared columns, n_l columns per
        epoch, D block diagonal with one n_l x n_l block per epoch) for the block projection of `_scan_kernel`, cached in
        prep. B D^-1 is (n_s, n_e n_l), D^-1 is (n_e, n_l n_l) with each block flattened row by row; a block with no
        weight takes its pseudo-inverse (0 for an empty epoch). With n_l = 1 this is the diagonal projection."""
        cached = prep.get("_schur")
        if cached is not None:
            return cached
        shared, local = prep["shared"], prep["local"]
        n_s, n_e, n_l = shared.shape[1], len(prep["epochs"]), local.shape[1]
        inv_right = np.ascontiguousarray(prep["normal_inverse"] @ prep["right"])
        w, epoch_of = prep["weights"], np.asarray(prep["epoch_of"], np.int64)
        a = shared.T @ (shared * w[:, None])
        prior = prep.get("shape_prior")
        if prior is not None and len(prior) == n_s:
            a = a + np.diag(prior)
        depth_prior = prep.get("depth_prior")
        b = np.zeros((n_s, n_e * n_l))
        d_inv = np.zeros((n_e, n_l * n_l))
        b_dinv = np.zeros((n_s, n_e * n_l))
        schur = a.copy()
        for e in range(n_e):
            points = epoch_of == e
            le, se, we = local[points], shared[points], w[points]
            block = le.T @ (le * we[:, None])
            if depth_prior is not None and len(depth_prior) == n_e:
                block[0, 0] += depth_prior[e]
            scale = np.max(np.abs(block)) if block.size else 0.0
            inverse = np.linalg.pinv(block, rcond=1e-12) if scale > 0 else np.zeros((n_l, n_l))
            be = se.T @ (le * we[:, None])
            cols = slice(n_l * e, n_l * (e + 1))
            b[:, cols] = be
            d_inv[e] = inverse.ravel()
            b_dinv[:, cols] = be @ inverse
            schur -= b_dinv[:, cols] @ be.T
        s_inv = np.linalg.pinv(schur)
        result = (np.ascontiguousarray(s_inv), np.ascontiguousarray(b_dinv), np.ascontiguousarray(d_inv), inv_right)
        prep["_schur"] = result
        return result

    def moving_taus(self, prep, periods):
        """Largest moon offset tau (days) of every period, cached per process for the same planet and grid."""
        periods = np.asarray(periods, float)
        key = (len(periods), float(periods[0]), float(periods[-1]), float(self.planet_mass),
               float(self.planet_impact_param), float(self.planet_duration), float(self.star_radius),
               float(self.star_mass), float(prep["max_period"]))
        cached = _TAU_CACHE.get(key)
        if cached is not None:
            return cached
        taus = np.empty(len(periods))
        for index, period in enumerate(periods):
            si = self.search_input(period, 0.0, self.planet_mass, prep["max_period"], self.planet_impact_param)
            taus[index] = self.compute_moon_ts(0.0, si.half_moon_orbit_transit_duration, si.half_moon_transit_duration)
        if len(_TAU_CACHE) > 16:
            _TAU_CACHE.clear()
        _TAU_CACHE[key] = taus
        return taus

    def moving_period_scan(self, prep, periods):
        """Best hypothesis at every given period over the phases and senses: arrays (gain, alpha, k2, q, sense)
        (compiled kernel, or the numpy reference with moving_numpy or without numba). A period no sense searches
        keeps gain -inf."""
        periods = np.asarray(periods, float)
        gain = np.full(len(periods), -np.inf)
        alpha, k2, q, sense_of = (np.zeros(len(periods)) for _ in range(4))
        numpy_path = njit is None or getattr(self, "moving_numpy", False)
        for sense in self.moving_senses():
            searched = self.moving_sense_periods(prep, periods, sense)
            if len(searched) == 0:
                continue
            index = np.searchsorted(periods, searched)
            taus = self.moving_taus(prep, searched)
            counts = self.moving_phase_count(taus)
            for count in np.unique(counts):
                group = counts == count
                alphas = np.linspace(0, 2 * np.pi, int(count), endpoint=False)
                if numpy_path:
                    rows = [self.moving_gain(prep, *self.moving_columns(prep, p, alphas, sense, t), tau=t)
                            for p, t in zip(searched[group], taus[group])]
                    g = np.array([row[0].max() for row in rows])
                    a_index = np.array([int(np.argmax(row[0])) for row in rows])
                    amps_a = np.array([row[1][i, 0] for row, i in zip(rows, a_index)])
                    amps_q = np.array([row[1][i, 1] for row, i in zip(rows, a_index)])
                else:
                    g, a_index, amps_a, amps_q = self.moving_kernel_arrays(prep, searched[group], sense, count,
                                                                           taus[group])
                target = index[group]
                better = g > gain[target]
                gain[target[better]] = g[better]
                alpha[target[better]] = alphas[a_index[better]]
                k2[target[better]] = amps_a[better]
                q[target[better]] = amps_q[better]
                sense_of[target[better]] = sense
        return gain, alpha, k2, q, sense_of

    def moving_ranks_nulls(self):
        """Whether the null and scrambled searches use the fast ranking of `moving_best_snr` (on the CPU)."""
        return njit is not None and not getattr(self, "moving_numpy", False) and bool(getattr(self, "moving_fast", True))

    def moving_best_snr(self, prep):
        """SNR of the best hypothesis of the grid, the one `moving_scan` gives (nan without a search).

        The null and the scrambled searches need nothing else, so the grid is ranked first with the fast approximate
        gains of `moving_rank_cpu` and only the periods that can hold the best one go through the exact kernel, which
        gives the SNR returned. moving_fast False scores the whole grid with `_scan_kernel`."""
        if prep is None or not self.moving_ranks_nulls():
            moving = self.moving_scan(prep)
            return np.nan if moving is None else float(moving["snr"])
        from sherlockpipe.exomoon import moving_rank_cpu
        periods, _ = self.moving_grid(prep["max_period"], prep.get("tau_widest"))
        best = -np.inf
        for sense in self.moving_senses():
            searched = self.moving_sense_periods(prep, periods, sense) if len(periods) else periods
            if len(searched) == 0:
                continue
            taus = self.moving_taus(prep, searched)
            counts = self.moving_phase_count(taus)

            gain, _, _ = moving_rank_cpu.best_gain(
                searched, taus, counts, **self.moving_kernel_inputs(prep, sense))
            best = max(best, gain)
        if not np.isfinite(best):
            return np.nan
        return float(np.sqrt(max(best, 0.0)) / float(getattr(self, "red_noise_factor", 1.0) or 1.0))

    def moving_scan(self, prep):
        """Search the moving-moon grid; return {snr, period, alpha, sense, k2, q, hypotheses, periods, ...} or None.

        Every period is scored exactly; the best SNR at each period is kept in moving_last_spectrum (periods, snr),
        the spectrum of the figures and the report. With cpus > 1 outside a worker process and no GPU the periods are
        split in chunks over a Pool (the result is the same)."""
        self.moving_last_spectrum = None
        if prep is None:
            return None
        periods, _ = self.moving_grid(prep["max_period"], prep.get("tau_widest"))
        if len(periods) == 0:
            return None
        cpus = int(getattr(self, "cpus", 1) or 1)
        parallel = cpus > 1 and not multiprocessing.current_process().daemon and len(periods) > 4 * cpus \
            and not self.moving_use_gpu(prep)  # the GPU takes the whole grid in one call
        if parallel:
            chunks = [chunk for chunk in np.array_split(periods, 8 * cpus) if len(chunk)]
            with Pool(processes=cpus, initializer=_set_moving_worker, initargs=(self, prep)) as pool:
                parts = pool.map(_moving_chunk, chunks)
            gain, alpha, k2, q, sense_of = (np.concatenate([part[i] for part in parts]) for i in range(5))
        else:
            gain, alpha, k2, q, sense_of = self.moving_period_scan(prep, periods)
        if not np.any(np.isfinite(gain)):
            return None
        noise = float(getattr(self, "red_noise_factor", 1.0) or 1.0)
        snr = np.where(np.isfinite(gain), np.sqrt(np.clip(gain, 0.0, None)) / noise, np.nan)
        self.moving_last_spectrum = (periods, snr)
        k = int(np.nanargmax(np.where(np.isfinite(gain), gain, -np.inf)))
        best = {"snr": float(snr[k]), "period": float(periods[k]), "alpha": float(alpha[k]),
                "sense": int(sense_of[k]) or 1, "k2": float(k2[k]), "q": float(q[k])}
        counts, capped = {}, 0
        for sense in self.moving_senses():
            phases, cut = self.moving_phase_need(self.moving_taus(prep, self.moving_sense_periods(prep, periods, sense)))
            counts[sense] = phases
            capped += int(np.sum(cut))
        best["hypotheses"] = int(sum(int(np.sum(c)) for c in counts.values()))
        phase_range = (int(min(np.min(c) for c in counts.values() if len(c))),
                       int(max(np.max(c) for c in counts.values() if len(c))))
        best["retrograde_periods"] = int(len(self.moving_sense_periods(prep, periods, -1))) \
            if -1 in self.moving_senses() else 0
        best["periods"] = int(len(periods))
        best["period_range"] = [float(periods[0]), float(periods[-1])]
        best["phases_capped"] = capped
        if capped:
            logging.warning("Moving-moon search: %d of %d periods need more than moving_max_phases = %d phases to keep "
                            "the moon within T14/4 between phases; their phase and period grid is coarser",
                            capped, len(periods), int(getattr(self, "moving_max_phases", 128)))
        logging.info("Moving-moon search: %d periods x %d-%d phases x %d senses (%d hypotheses), best SNR %.2f at "
                     "P=%.4f d, alpha=%.3f rad, %s ((R_m/R_*)^2 %.2e, q %.3g)", len(periods), phase_range[0],
                     phase_range[1], len(self.moving_senses()), best["hypotheses"],
                     best["snr"], best["period"], best["alpha"],
                     "retrograde" if best["sense"] < 0 else "prograde", best["k2"], best["q"])
        return best

    def moving_timing_check(self, result):
        """Does the moving-moon hypothesis predict the measured planet timing? dict or None.

        The search takes the moon from the photometry alone: each planet sits at its measured mid-time, so the
        barycentre wobble of a heavy moon is absorbed by the timing, and a timing variation from another planet cannot
        choose the moon. This check then asks whether the measured timing holds the wobble that this moon can make.
        The wobble moves the planet by A p_e with p_e = -cos(alpha + sense phi_e), phi_e the moon phase at each
        predicted epoch, and A = q tau. Its amplitude is fitted to the measured offsets, after an offset and a slope,
        within 0 <= A <= q_cap tau, where q_cap is the bound of the photometric fit for the moon found:
        min(q_max, q_per_k15 k2^1.5) at the largest moon density, and the wobble bound of the search (shift_max). The
        p value is a one-sided t test of that amplitude against the scatter left in the offsets (n - 3 degrees of
        freedom). A moon the photometry barely sees can make only a small wobble, so the timing cannot confirm it
        alone, while a heavy moon that moves its planet gets the evidence of its wobble. (2026-12-13: with a free
        amplitude ranked among random hypotheses, moons at photometric fap_upper 0.6-0.9 became weak candidates on
        planets that their companions move, Kepler-90 e, Kepler-20 d and KOI-1790.01: random hypotheses do not hold
        structured timing variations, and nothing tied the wobble to the moon.)

        Returns
        -------
        dict or None
            {r2 (share of the offsets' variance the bounded wobble explains), p, epochs, amplitude_minutes,
            amplitude_max_minutes, free_amplitude_minutes}; None without a result, without the prepared curve or
            with fewer than MOVING_TIMING_MIN_EPOCHS measured mid-times.
        """
        prep = getattr(self, "moving_prep", None)
        if result is None or prep is None or not np.isfinite(result.get("snr", np.nan)):
            return None
        ttvs = np.asarray(getattr(self, "ttvs", []) or [], dtype=float)
        if len(ttvs) != len(self.bary_t0s) or len(ttvs) < self.MOVING_TIMING_MIN_EPOCHS or not np.all(np.isfinite(ttvs)):
            return None
        # The pattern phases at the predicted (linear) epochs, not at the measured mid-times: those hold the very timing
        # variations tested (2026-12-09).
        centres = self.moving_epochs()
        numbers = np.round((centres - self.planet_t0) / self.planet_period)
        base = np.column_stack([np.ones_like(numbers), numbers])
        residual0 = ttvs - base @ np.linalg.lstsq(base, ttvs, rcond=None)[0]
        total = float(np.sum(residual0 ** 2))
        n_free = len(ttvs) - 3
        if total <= 0 or n_free <= 0:
            return None
        period, sense = float(result["period"]), float(result.get("sense", 1))
        phase = ((centres - self.planet_t0) % period) / period * 2 * np.pi
        pattern = -np.cos(float(result["alpha"]) + sense * phase)
        q = pattern - base @ np.linalg.lstsq(base, pattern, rcond=None)[0]
        norm, projection = float(q @ q), float(q @ residual0)
        tau = self.moving_tau(prep, period)
        k2 = max(float(result.get("k2", 0.0)), 0.0)
        q_cap = min(float(prep["q_max"]), float(prep["q_per_k15"]) * k2 ** 1.5)
        if tau > 0:
            q_cap = min(q_cap, float(prep.get("shift_max", np.inf)) / tau)
        a_max = max(q_cap * tau, 0.0)
        free = projection / norm if norm > 0 else 0.0
        amplitude = min(max(free, 0.0), a_max)
        gain = 2 * amplitude * projection - amplitude ** 2 * norm
        if amplitude > 0:
            sigma = np.sqrt(max(total - gain, 1e-300) / n_free)
            p = float(stats.t.sf(amplitude * np.sqrt(norm) / sigma, n_free))
        else:
            p = 1.0
        r2 = gain / total if amplitude > 0 else 0.0
        logging.info("Planet-timing check of the moving-moon hypothesis: wobble %.2f min (at most %.2f min for this "
                     "moon), %.0f %% of the timing variance of %d epochs, p = %.3g", amplitude * 1440, a_max * 1440,
                     100 * r2, len(ttvs), p)
        return {"r2": float(r2), "p": p, "epochs": int(len(ttvs)), "amplitude_minutes": amplitude * 1440,
                "amplitude_max_minutes": a_max * 1440, "free_amplitude_minutes": free * 1440}

    def moving_tau(self, prep, period):
        """The largest moon offset tau (days) of one period (`moving_taus` for one value)."""
        si = self.search_input(period, 0.0, self.planet_mass, prep["max_period"], self.planet_impact_param)
        return float(self.compute_moon_ts(0.0, si.half_moon_orbit_transit_duration, si.half_moon_transit_duration))

    @staticmethod
    def _projected_gain(design, weights, residual, moon, wobble, k2_max, q_max, q_per):
        """Bounded gain and amplitudes of one hypothesis on a subset of the curve (dense projection)."""
        if len(residual) == 0 or not np.any(weights > 0):
            return None
        inv = np.linalg.pinv(design.T @ (design * weights[:, None]))
        right = design.T @ (weights * residual)
        cm, cw = (moon * weights) @ design, (wobble * weights) @ design
        m00 = float(np.sum(weights * moon * moon) - cm @ inv @ cm)
        m11 = float(np.sum(weights * wobble * wobble) - cw @ inv @ cw)
        m01 = float(np.sum(weights * moon * wobble) - cm @ inv @ cw)
        v0 = float((moon * weights) @ residual - cm @ inv @ right)
        v1 = float((wobble * weights) @ residual - cw @ inv @ right)
        if m00 <= 0:
            return None
        return _bounded_best(m00, m11, m01, v0, v1, k2_max, q_max, q_per)

    def moving_fit_best(self, prep, result):
        """The fit of the selected moving-moon hypothesis and its diagnostics: dict or None.

        The moon and wobble amplitudes of `result` are kept and the planet freedoms refitted with them, so the
        planet corrections, the moon flux and the per-epoch quantities describe the hypothesis that decides:

        - k2, q, radius (R_earth), tau and the moon and wobble flux of every prepared point; radius_measured from
          the amplitude of the moon column alone without the bounds (a dip deeper than the searched range shows);
        - planet: the shared corrections (offset, mid-time in minutes, a/R* and limb-darkening changes, b^2) and the
          depth correction of every epoch (ppm);
        - epochs: per epoch its planet mid-time, the moon mid-time (deepest point of the moon model, None when the
          moon does not cross the star in the data), the moon depth (ppm), the SNR of that epoch alone and without
          it (the same bounded fit on those points, planet freedoms included), and the share of its moon signal
          within the planet transit;
        - in_transit_fraction (all epochs), loo_snr_min and single_event (leaving one epoch out keeps less than
          SINGLE_EVENT_SNR_FRACTION of the SNR, or one epoch only).
        """
        if prep is None or result is None or not np.isfinite(result.get("snr", np.nan)):
            return None
        period, alpha, sense = float(result["period"]), float(result["alpha"]), int(result.get("sense", 1))
        tau = self.moving_tau(prep, period)
        moon, wobble = self.moving_columns(prep, period, np.array([alpha]), sense, tau)
        moon, wobble = moon[0], wobble[0]
        k2, q = float(result["k2"]), float(result["q"])
        w, r, design = prep["weights"], prep["residual"], prep["design"]
        target = r - k2 * moon - q * wobble
        coefficients = prep["normal_inverse"] @ (design.T @ (w * target))
        n_s = prep["shared"].shape[1]
        names = ["offset", "duration", "t0"] + (["impact_squared"] if n_s == 6 else []) + ["u1", "u2"]
        steps = {"duration": self.MOVING_SCALE_STEP, "impact_squared": self.MOVING_IMPACT_STEP,
                 "u1": self.MOVING_LD_STEP, "u2": self.MOVING_LD_STEP}
        shared = {}
        for name, value in zip(names, coefficients[:n_s]):
            shared[name] = float(value) * steps.get(name, 1.0)
        shared["t0_minutes"] = shared.pop("t0") * 1440
        shared["a_over_rstar_fraction"] = shared.pop("duration")
        rp2 = self.null_planet_params().rp ** 2
        n_l = prep["local"].shape[1]
        epoch_depths = [float(c) * 2 * self.MOVING_SCALE_STEP * rp2 * 1e6 for c in coefficients[n_s::n_l]]
        noise = float(getattr(self, "red_noise_factor", 1.0) or 1.0)
        bounds = (float(prep["k2_max"]), self.moving_q_cap(prep, tau), float(prep["q_per_k15"]))
        epoch_of, dt = prep["epoch_of"], prep["dt"]
        centres = np.asarray(prep["epochs"], float)
        moon_flux = k2 * moon
        inside = np.abs(dt) < self.planet_duration / 2
        epochs = []
        n_e = len(centres)
        for e in range(n_e):
            points = epoch_of == e
            covered = points & (moon < 0)
            entry = {"t0": float(centres[e]), "moon_t0": None, "moon_depth_ppm": None, "snr": None, "loo_snr": None,
                     "in_transit_fraction": None, "planet_depth_correction_ppm": epoch_depths[e]}
            if np.any(covered):
                deepest = np.flatnonzero(covered)[np.argmin(moon[covered])]
                entry["moon_t0"] = float(centres[e] + dt[deepest])
                entry["moon_depth_ppm"] = float(-moon_flux[deepest] * 1e6)
                total = float(np.sum(-moon[covered]))
                entry["in_transit_fraction"] = float(np.sum(-moon[covered & inside]) / total) if total > 0 else None
                columns = np.r_[np.arange(n_s), n_s + n_l * e + np.arange(n_l)]
                alone = self._projected_gain(design[points][:, columns], w[points], r[points], moon[points],
                                             wobble[points], *bounds)
                entry["snr"] = None if alone is None else float(np.sqrt(max(alone[0], 0.0))) / noise
            if n_e > 1:
                others = ~points
                kept = np.delete(np.arange(n_e), e)
                columns = np.r_[np.arange(n_s), (n_s + n_l * kept[:, None] + np.arange(n_l)[None, :]).ravel()]
                rest = self._projected_gain(design[others][:, columns], w[others], r[others], moon[others],
                                            wobble[others], *bounds)
                entry["loo_snr"] = None if rest is None else float(np.sqrt(max(rest[0], 0.0))) / noise
            epochs.append(entry)
        loos = [e["loo_snr"] for e in epochs if e["loo_snr"] is not None and e["moon_t0"] is not None]
        loo_min = float(min(loos)) if loos else None
        snr = float(result["snr"])
        fraction = getattr(self, "SINGLE_EVENT_SNR_FRACTION", 0.5)
        single = bool(n_e < 2 or loo_min is None or loo_min < fraction * snr) if snr > 0 else None
        total = float(np.sum(-moon[moon < 0]))
        in_transit = float(np.sum(-moon[(moon < 0) & inside]) / total) if total > 0 else None
        radius = float(np.sqrt(max(k2, 0.0)) * self.star_radius / R_earth_to_R_sun)
        # The measured amplitude: the moon column alone, planet freedoms projected out, without the bounds (audit item
        # H15: a dip deeper than the searched range is reported as measured and flagged, not limited to it).
        cross = (moon * w) @ design
        m00 = float(np.sum(w * moon * moon) - cross @ prep["normal_inverse"] @ cross)
        v0 = float((moon * w) @ r - cross @ prep["normal_inverse"] @ prep["right"])
        k2_free = max(v0 / m00, 0.0) if m00 > 0 else 0.0
        radius_measured = float(np.sqrt(k2_free) * self.star_radius / R_earth_to_R_sun)
        # Its uncertainty (2026-12-14): the depth is linear in k2, with error noise / sqrt(m00) (red noise included); a
        # depth at or below zero means there is no moon dip, reported as a 2-sigma upper limit on the radius instead.
        to_radius = self.star_radius / R_earth_to_R_sun
        k2_signed = float(v0 / m00) if m00 > 0 else float("nan")
        k2_sigma = float(noise / np.sqrt(m00)) if m00 > 0 else float("nan")
        if np.isfinite(k2_signed) and k2_signed > 0:
            radius_measured_err = float(0.5 * radius_measured * k2_sigma / k2_signed)
        else:
            radius_measured_err = float("nan")
        radius_upper = float(np.sqrt(max(k2_signed, 0.0) + 2 * k2_sigma) * to_radius) if np.isfinite(k2_sigma) \
            else float("nan")
        # How much of the SNR the moon dip carries: the same bounded fit with the planet wobble switched off. A signal
        # the wobble carries is a pattern of planet shifts, for which the bound only demands the smallest moon that
        # may pull that hard (q <= q_per k2^1.5), not a dip in the data.
        dip = _bounded_best(m00, 0.0, 0.0, v0, 0.0, bounds[0], 0.0, bounds[2])
        dip_snr = float(np.sqrt(max(dip[0], 0.0))) / noise
        dip_fraction = float(min(dip_snr / snr, 1.0) ** 2) if snr > 0 else None
        return {"period": period, "alpha": alpha, "sense": sense, "tau": tau, "k2": k2, "q": q, "radius": radius,
                "k2_measured": k2_free, "radius_measured": radius_measured,
                "k2_measured_signed": k2_signed, "k2_measured_sigma": k2_sigma,
                "radius_measured_err": radius_measured_err, "radius_upper_2sigma": radius_upper,
                "dip_snr": dip_snr, "dip_fraction": dip_fraction,
                "snr": snr, "moon_flux": moon_flux, "wobble_flux": q * wobble,
                "planet_correction_flux": design @ coefficients, "planet": {"shared": shared,
                                                                            "epoch_depths_ppm": epoch_depths},
                "epochs": epochs, "in_transit_fraction": in_transit, "loo_snr_min": loo_min, "single_event": single}

    def moving_absorbed_fraction(self, before_planet_fit, prep, fit):
        """Share of the selected moon that the planet fit absorbs: float or None (audit item B3, moving model).

        The fitted moon (its flux at the prepared points) is added to the curve before the planet fit and the planet
        stage is repeated on that copy; the moon amplitude the moving fit then finds at the same hypothesis, minus
        the one of the real data, over the added amplitude, is what the planet left to the moon. One minus it is the
        absorbed share. Linear in the moon, so a moon already in the data does not change it to first order."""
        if fit is None or prep is None or fit["k2"] <= 0:
            return None
        try:
            time = np.asarray(before_planet_fit.time, float)
            index = np.searchsorted(time, prep["time"])
            index = np.clip(index, 0, len(time) - 1)
            matched = np.abs(time[index] - prep["time"]) < 1e-9
            flux = np.array(before_planet_fit.flux, dtype=float)
            flux[index[matched]] = flux[index[matched]] + fit["moon_flux"][matched]
            copy_search = copy.copy(before_planet_fit)
            previous = logging.root.manager.disable
            logging.disable(logging.WARNING)
            try:
                with tempfile.TemporaryDirectory() as plots_dir:
                    copy_search.object_dir = plots_dir
                    copy_search.stage_plots = False
                    copy_search.subtract_planet_transit(time, flux, before_planet_fit.flux_err)
                    injected = copy_search.moving_prepare(time, flux, before_planet_fit.flux_err)
            finally:
                logging.disable(previous)
            if injected is None:
                return None

            def amplitude(p):
                """The moon amplitude of the linear fit (no bounds, no wobble), planet freedoms projected out."""
                moon = copy_search.moving_columns(p, fit["period"], np.array([fit["alpha"]]), fit["sense"],
                                                  fit["tau"])[0][0]
                w, design, inv = p["weights"], p["design"], p["normal_inverse"]
                cross = (moon * w) @ design
                m00 = float(np.sum(w * moon * moon) - cross @ inv @ cross)
                v0 = float((moon * w) @ p["residual"] - cross @ inv @ p["right"])
                return v0 / m00 if m00 > 0 else 0.0

            gained = amplitude(injected) - amplitude(prep)
            return float(np.clip(1 - gained / fit["k2"], -1.0, 2.0))
        except Exception as error:  # a diagnostic only: never stop the search
            logging.warning("Absorbed-fraction test failed: %s", error)
            return None
