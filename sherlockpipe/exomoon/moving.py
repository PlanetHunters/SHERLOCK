"""Moving-moon search: the moon followed point by point through each transit, with the planet barycentre wobble.

The template search stacks each epoch at the moon window and treats the moon dip as separate from the planet. A moon
close to its planet never leaves the transit and moves a large part of its orbit during it: its dip overlaps the
planet and changes shape, and the per-epoch planet corrections of the joint fit absorb it. This search works on the
detrended curve over the fitted planet at the linear ephemeris (no per-epoch timing or depth correction), and for each
hypothesis (moon period P, phase alpha) builds two columns:

- moon: the small-body occultation of the quadratic limb-darkened star at the moon's distance from the star centre,
  the moon at sky x = v_p ((t - T_e) - tau cos(phi_e + 2 pi (t - T_e) / P)) relative to the star, tau = a_m / v_p,
  phi_e the moon phase at the epoch (the convention of `moon_crossing_offsets`); amplitude (R_m / R_*)^2;
- wobble: the planet displaced opposite the moon, F(t + q tau cos(...)) - F(t), linearised as -dF/dt0 tau cos(...);
  amplitude q = M_m / M_p.

Both amplitudes are fitted by weighted least squares together with planet freedoms. With moving_epoch_planet
(default) each epoch's planet sits at its fitted mid-time (bary_t0s + ttvs, in the frame of the unshifted curve)
and has its own depth correction (and mid-time correction with moving_epoch_t0), with a shared flux offset,
mid-time and duration correction; the moon offsets
are measured from that planet. Without it, one depth, mid-time and duration correction for all epochs at the linear
ephemeris (the first candidate, 2026-12-02: planet timing variations of 36 min were taken as a deep moon on top of the
planet). The orbital senses searched are moving_senses (default prograde only): in this projected model the offset
-tau cos(alpha + s (phase + omega dt)) of the retrograde sense at phase alpha is that of the prograde sense at -alpha
at every time, the moon's motion during the transit included, so a second sense repeats every hypothesis (2026-12-08:
gains equal to 1e-13 on PLATO curves). The amplitudes stay within 0 <= (R_m/R_*)^2 <= (R_max/R_*)^2 and
0 <= q <= q_max (the largest searched radius at the largest moon density). The statistic is the square root of the
chi-squared gain over the planet freedoms alone, divided by the red-noise factor, as the template SNR. Mutual
planet-moon events are not modelled.

Planet-timing check (`moving_timing_check`): the moon is chosen by the photometry alone, so its barycentre wobble,
absorbed by the measured planet mid-times, adds no evidence; afterwards the hypothesis found predicts the per-epoch
planet offsets, and their match with the measured mid-times, ranked against random hypotheses on the same times, is
joined with the photometric false-alarm probability (`combined_false_alarm`). A timing variation from another planet
cannot choose the moon, and a heavy moon's wobble still counts.

The period grid keeps the moon phase at the last epoch within pi / moving_phases of every hypothesis:
P_{k+1} = P_k (1 + P_k / (moving_phases T)), T the epoch baseline, with moving_phases phases per period.
"""
import logging
import multiprocessing
from multiprocessing import Pool

import numpy as np

from sherlockpipe.exomoon.constants import R_earth_to_R_sun
from sherlockpipe.exomoon.orbits import forecast_moon_mass


try:
    from numba import njit
except ImportError:  # the pure numpy path is used
    njit = None


def _coupled_best(m00, m11, m01, v0, v1, a_max, q_max, q_per):
    """Best (gain, a, q) of the bounded, coupled two-amplitude fit (scalar version of `moving_gain`)."""
    best_gain, best_a, best_q = 0.0, 0.0, 0.0
    det = m00 * m11 - m01 * m01
    for case in range(3):
        if case == 0:
            if det > 0:
                a = (v0 * m11 - v1 * m01) / det
                q = (v1 * m00 - v0 * m01) / det
            else:
                a, q = 0.0, 0.0
        elif case == 1:
            a = v0 / m00 if m00 > 0 else 0.0
            q = 0.0
        else:
            a = v0 / m00 if m00 > 0 else 0.0
            a = min(max(a, 0.0), a_max)
            q = 1e300
        # coupled clipping, then refit a for that q, then clip q again (as `moving_gain`)
        a = min(max(a, 0.0), a_max)
        q_cap = min(q_max, q_per * a ** 1.5)
        q = min(max(q, 0.0), q_cap)
        a = min(max((v0 - m01 * q) / m00, 0.0), a_max) if m00 > 0 else 0.0
        q_cap = min(q_max, q_per * a ** 1.5)
        q = min(max(q, 0.0), q_cap)
        g = 2 * (a * v0 + q * v1) - (a * a * m00 + 2 * a * q * m01 + q * q * m11)
        if g != g:
            g = 0.0
        if g > best_gain:
            best_gain, best_a, best_q = g, a, q
    return best_gain, best_a, best_q


def _scan_kernel(periods, taus, cos_alpha, sin_alpha, epochs, planet_t0, epoch_of, dt, w, r, shared, local, t0col, inv,
                 right, speed, impact, u1, u2, i_norm, a_max, q_max, q_per, sense, t_on, t_w, t_y, t_n, t_minv, t_xwy,
                 t_scale, use_schur, s_inv, b_mat, d_inv, inv_right):
    """For every period, the best phase: (gain, alpha index, a, q) arrays. Same model as `moving_scan_periods_numpy`.

    The planet design is shared columns (n, n_s) plus per-epoch columns (n, n_l): column n_s + n_l e + j of point i is
    local[i, j] if the point belongs to epoch e, else 0. sense is +1 (prograde) or -1 (retrograde).
    With t_on, each phase also gets the joint planet-timing gain (see `moving_timing_gain`), times t_scale.

    Speed (2026-12-08, same results up to rounding):
    - the wobble sums come from phase-free moments of the planet-transit points (the wobble is linear in the cosine
      and sine of the phase), and the moon-dip sums only from the points the moon covers; a point farther than
      tau + 1 / speed from the planet centre cannot hold the moon for any phase and is skipped;
    - with use_schur (one per-epoch column, n_l = 1) the projection on the planet design uses its block structure:
      N = [[A, B], [B^T, D]] with D diagonal, so x^T N^-1 y = t_x^T S^-1 t_y + sum x_l d^-1 y_l with
      t_x = x_s - B d^-1 x_l and S = A - B d^-1 B^T (s_inv, b_mat, d_inv; `moving_schur`), O(n_s n_e) instead of
      O((n_s + n_e)^2) per phase; inv_right = N^-1 right."""
    n_p, n_a, n = len(periods), len(cos_alpha), len(dt)
    n_e = len(epochs)
    n_s, n_l = shared.shape[1], local.shape[1]
    n_c = n_s + n_l * n_e
    out_gain = np.zeros(n_p)
    out_alpha = np.zeros(n_p, dtype=np.int64)
    out_a = np.zeros(n_p)
    out_q = np.zeros(n_p)
    smm = np.zeros(n_a); sww = np.zeros(n_a); smw = np.zeros(n_a); smr = np.zeros(n_a); swr = np.zeros(n_a)
    smd = np.zeros((n_a, n_c)); swd = np.zeros((n_a, n_c))
    phase_e = np.zeros(n_e)
    two_pi = 2 * np.pi
    b2 = impact * impact
    reach = 1.0 / speed if speed > 0 else np.inf
    tx_m = np.zeros(n_s); tx_w = np.zeros(n_s); sx_m = np.zeros(n_s); sx_w = np.zeros(n_s)
    wcd = np.zeros(n_c); wsd = np.zeros(n_c)
    for k in range(n_p):
        period, tau = periods[k], taus[k]
        omega = two_pi / period
        for e in range(n_e):
            phase_e[e] = ((epochs[e] - planet_t0) % period) / period * two_pi
        smm[:] = 0.0; sww[:] = 0.0; smw[:] = 0.0; smr[:] = 0.0; swr[:] = 0.0; smd[:, :] = 0.0; swd[:, :] = 0.0
        # Wobble sums from phase-free moments: wob = -t0col tau (c0 cos(alpha) - s0 sin(alpha)) is linear in the
        # phase's cosine and sine, so its sums over the planet-transit points (t0col != 0) are combinations of
        # moments of c0 and s0, computed once per period instead of once per phase.
        wcc = 0.0; wss = 0.0; wcs = 0.0; wcr = 0.0; wsr = 0.0
        wcd[:] = 0.0; wsd[:] = 0.0
        for i in range(n):
            ti = t0col[i]
            if ti == 0.0:
                continue
            theta = sense * (phase_e[epoch_of[i]] + omega * dt[i])
            c0, s0 = np.cos(theta), np.sin(theta)
            a2 = w[i] * ti * ti
            wcc += a2 * c0 * c0; wss += a2 * s0 * s0; wcs += a2 * c0 * s0
            b1 = w[i] * ti
            bc, bs = b1 * c0, b1 * s0
            wcr += bc * r[i]; wsr += bs * r[i]
            base = n_s + n_l * epoch_of[i]
            for col in range(n_s):
                wcd[col] += bc * shared[i, col]
                wsd[col] += bs * shared[i, col]
            for col in range(n_l):
                wcd[base + col] += bc * local[i, col]
                wsd[base + col] += bs * local[i, col]
        for j in range(n_a):
            ca, sa = cos_alpha[j], sin_alpha[j]
            sww[j] = tau * tau * (ca * ca * wcc + sa * sa * wss - 2 * ca * sa * wcs)
            swr[j] = -tau * (ca * wcr - sa * wsr)
            for col in range(n_c):
                swd[j, col] = -tau * (ca * wcd[col] - sa * wsd[col])
        # Moon-dip sums: only where the moon covers the star (|x| < 1); a point farther than tau + 1 / speed from the
        # planet centre cannot hold the moon at any phase.
        for i in range(n):
            di = dt[i]
            if abs(di) - tau >= reach:
                continue
            theta = sense * (phase_e[epoch_of[i]] + omega * di)
            c0, s0 = np.cos(theta), np.sin(theta)
            wi, ri, ti = w[i], r[i], t0col[i]
            base = n_s + n_l * epoch_of[i]
            for j in range(n_a):
                c = c0 * cos_alpha[j] - s0 * sin_alpha[j]
                x = speed * (di - tau * c)
                r2 = x * x + b2
                if r2 >= 1.0:
                    continue
                mu = np.sqrt(1.0 - r2)
                m = -(1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2) / i_norm
                wm = wi * m
                smm[j] += wm * m; smr[j] += wm * ri; smw[j] -= wm * ti * tau * c
                for col in range(n_s):
                    smd[j, col] += wm * shared[i, col]
                for col in range(n_l):
                    smd[j, base + col] += wm * local[i, col]
        best = -1.0
        for j in range(n_a):
            m00, m11, m01, v0, v1 = smm[j], sww[j], smw[j], smr[j], swr[j]
            if use_schur:
                for p1 in range(n_c):
                    v0 -= smd[j, p1] * inv_right[p1]
                    v1 -= swd[j, p1] * inv_right[p1]
                for a1 in range(n_s):
                    tm, tw = smd[j, a1], swd[j, a1]
                    for e in range(n_e):
                        tm -= b_mat[a1, e] * d_inv[e] * smd[j, n_s + e]
                        tw -= b_mat[a1, e] * d_inv[e] * swd[j, n_s + e]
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
                    xm, xw = smd[j, n_s + e], swd[j, n_s + e]
                    m00 -= xm * d_inv[e] * xm
                    m11 -= xw * d_inv[e] * xw
                    m01 -= xm * d_inv[e] * xw
            for p1 in range(n_c if not use_schur else 0):
                im_p, iw_p = 0.0, 0.0
                for p2 in range(n_c):
                    im_p += inv[p1, p2] * smd[j, p2]
                    iw_p += inv[p1, p2] * swd[j, p2]
                m00 -= smd[j, p1] * im_p
                m11 -= swd[j, p1] * iw_p
                m01 -= smd[j, p1] * iw_p
                v0 -= im_p * right[p1]
                v1 -= iw_p * right[p1]
            g, amp_a, amp_q = _coupled_best(m00, m11, m01, v0, v1, a_max, q_max, q_per)
            if t_on:
                # wobble pattern of the measured planet offsets, -cos(alpha + sense phase_e), after an offset and a
                # slope (weights t_w); amplitude A = q tau within 0 <= q <= min(q_max, q_per a^1.5)
                xp0 = 0.0; xp1 = 0.0; pwp = 0.0; pwy = 0.0
                for e in range(n_e):
                    ce = np.cos(sense * phase_e[e]); se = np.sin(sense * phase_e[e])
                    pe = -(ce * cos_alpha[j] - se * sin_alpha[j])
                    wp = t_w[e] * pe
                    xp0 += wp; xp1 += wp * t_n[e]; pwp += wp * pe; pwy += wp * t_y[e]
                m_t = pwp - (xp0 * (t_minv[0, 0] * xp0 + t_minv[0, 1] * xp1) + xp1 * (t_minv[1, 0] * xp0 + t_minv[1, 1] * xp1))
                v_t = pwy - (xp0 * (t_minv[0, 0] * t_xwy[0] + t_minv[0, 1] * t_xwy[1]) + xp1 * (t_minv[1, 0] * t_xwy[0] + t_minv[1, 1] * t_xwy[1]))
                if m_t > 0 and v_t > 0:
                    amp_max = min(q_max, q_per * amp_a ** 1.5) * tau
                    amp = min(v_t / m_t, amp_max)
                    g += t_scale * (2 * amp * v_t - amp * amp * m_t)
            if g > best:
                best = g
                out_gain[k], out_alpha[k], out_a[k], out_q[k] = g, j, amp_a, amp_q
    return out_gain, out_alpha, out_a, out_q


if njit is not None:
    _coupled_best = njit(cache=True)(_coupled_best)
    _scan_kernel = njit(cache=True, fastmath=True)(_scan_kernel)


_MOVING_WORKER = None
_TAU_CACHE = {}  # per process: the moon offsets tau of a period grid, the same for every null of a target


def _set_moving_worker(search, prep):
    global _MOVING_WORKER
    _MOVING_WORKER = (search, prep)


def _moving_chunk(periods):
    search, prep = _MOVING_WORKER
    return search.moving_scan_periods(prep, periods)


def _moving_rank_chunk(periods):
    search, prep = _MOVING_WORKER
    return search.moving_kernel_arrays(prep, periods)[0]


class MovingMoonSearch:
    """Moving-moon search mixed into ExoMoonLeastSquares (see the module docstring)."""

    MOVING_MAX_STEP = 0.01      # largest relative period step
    MOVING_DERIVATIVE_STEP = 1e-4  # days, numerical mid-time derivative of the planet model
    MOVING_SCALE_STEP = 0.01    # relative radius / semi-major axis step of the depth / duration columns

    def moving_epochs(self):
        """Linear-ephemeris epochs of the searched transits."""
        numbers = np.round((np.asarray(self.bary_t0s, dtype=float) - self.planet_t0) / self.planet_period)
        return self.planet_t0 + numbers * self.planet_period

    def moving_prepare(self, time, flux, flux_err):
        """Return the residual curve, the shared planet design and its normal equations, or None.

        time, flux and flux_err are the detrended curve before the planet subtraction.
        """
        if flux_err is None:
            return None
        time, flux, flux_err = (np.asarray(a, dtype=float) for a in (time, flux, flux_err))
        epochs = self.moving_epochs()
        per_epoch = bool(getattr(self, "moving_epoch_planet", True))
        # The planet of each epoch: at its fitted mid-time (planet frame) with per-epoch freedoms, or at the linear
        # ephemeris. The moon phase keeps the linear epochs (the moon orbits the planet whatever the planet timing).
        centres = epochs
        if per_epoch:
            # The fitted mid-times in the frame of the curve given here (before the planet subtraction, which is
            # where `move_to_barycentre_frame` shifts the epochs): bary_t0s + ttvs. Not `planet_mid_times`, which
            # removes that shift and so gives the linear ephemeris whenever a timing model is fitted, leaving the
            # planet timing variations in the residuals (2026-12-05: false moons of SNR 14-38 on companion TTVs).
            ttvs = np.asarray(getattr(self, "ttvs", []), dtype=float)
            if getattr(self, "moving_planet_frame", "measured") == "model":
                # 2026-12-07, one timing model: the planet at the fitted timing model (the nuisance part, none,
                # linear or linear + sinusoid by BIC, `observed_timing_prior`), not at each measured mid-time. The
                # per-epoch departures from it, where a moon's wobble lives, stay in the data for the wobble column,
                # tied to the moon phase; a smooth variation from another body goes into the model.
                ttvs = np.asarray(getattr(self, "ttv_prior_centres", None) or [], dtype=float)
            if len(ttvs) == len(epochs) and np.all(np.isfinite(ttvs)):
                centres = np.asarray(self.bary_t0s, dtype=float) + ttvs
        planet_mass = float(np.max(self.planet_mass_grid))
        max_period = self.max_moon_period(planet_mass)
        widest = self.search_input(max_period, 0.0, self.planet_mass, max_period, self.planet_impact_param)
        tau_max = self.compute_moon_ts(0.0, widest.half_moon_orbit_transit_duration, widest.half_moon_transit_duration)
        reach = self.planet_duration / 2 + tau_max + widest.half_moon_transit_duration
        epoch_of = np.full(len(time), -1)
        dt = np.full(len(time), np.nan)
        for index, centre in enumerate(centres):
            near = np.abs(time - centre) < reach
            epoch_of[near] = index
            dt[near] = time[near] - centre
        keep = (epoch_of >= 0) & np.isfinite(flux) & np.isfinite(flux_err) & (flux_err > 0)
        if np.count_nonzero(keep) < 10:
            return None
        time, flux, flux_err, epoch_of, dt = time[keep], flux[keep], flux_err[keep], epoch_of[keep], dt[keep]
        params = self.null_planet_params()
        exposure = self.exposure_at(time)

        def planet(shift=0.0, rp_scale=1.0, a_scale=1.0):
            p = self.null_planet_params()
            p.t0, p.rp, p.a = 0.0, p.rp * rp_scale, p.a * a_scale
            return self.transit_model(p, dt + shift, exposure).light_curve(p)

        model = planet()
        h = self.MOVING_DERIVATIVE_STEP
        t0_column = -(planet(h) - planet(-h)) / (2 * h)     # dF/dt0
        depth_column = planet(rp_scale=1 + self.MOVING_SCALE_STEP) - model
        duration_column = planet(a_scale=1 + self.MOVING_SCALE_STEP) - model
        if per_epoch and getattr(self, "moving_epoch_t0", False):
            shared = np.column_stack([np.ones_like(model), duration_column])
            local = np.column_stack([depth_column, t0_column])
        elif per_epoch:
            # Per-epoch depth, shared mid-time correction: a free mid-time per epoch absorbs a moon dip near the
            # planet limb (the moon SNR of heavy or wide moons halves), while the planet frame already carries the
            # measured timing of every epoch.
            shared = np.column_stack([np.ones_like(model), duration_column, t0_column])
            local = depth_column[:, None]
        else:
            shared = np.column_stack([np.ones_like(model), depth_column, t0_column, duration_column])
            local = np.zeros((len(model), 0))
        design = self.moving_dense_design(shared, local, epoch_of, len(epochs))
        weights = 1.0 / flux_err ** 2
        residual = flux / model - 1.0
        normal_inverse = np.linalg.pinv(design.T @ (design * weights[:, None]))
        right = design.T @ (weights * residual)
        inclination = np.deg2rad(params.inc)
        k2_max = (self.max_radius * R_earth_to_R_sun / self.star_radius) ** 2
        moon_mass = forecast_moon_mass(self.max_radius, self.max_moon_density)
        q_max = (moon_mass if moon_mass is not None else 0.0) / self.planet_mass
        # q of a moon of (R_m/R_*)^2 = k2 at the largest moon density: q <= q_per_k15 * k2^1.5, so the wobble needs a
        # moon dip of a matching size (a timing variation from elsewhere cannot pass as a moon on its own).
        star_radius_m = self.star_radius * 6.957e8
        q_per_k15 = self.max_moon_density * 1000.0 * 4 / 3 * np.pi * star_radius_m ** 3 / (self.planet_mass * 5.9722e24)
        tau_widest = float(self.compute_moon_ts(0.0, widest.half_moon_orbit_transit_duration,
                                                widest.half_moon_transit_duration))
        prep = {"epochs": epochs, "tau_widest": tau_widest, "epoch_of": epoch_of, "dt": dt, "weights": weights, "residual": residual,
                "design": design, "shared": np.ascontiguousarray(shared), "local": np.ascontiguousarray(local),
                "normal_inverse": normal_inverse, "right": right, "t0_column": t0_column,
                "speed": 2 * np.pi * params.a / self.planet_period, "impact": params.a * np.cos(inclination),
                "u": tuple(params.u), "k2_max": k2_max, "q_max": q_max, "q_per_k15": q_per_k15, "max_period": max_period,
                "chi2_planet": float(np.sum(weights * residual ** 2) - right @ normal_inverse @ right)}
        prep["timing"] = self.moving_timing_data(epochs) if getattr(self, "moving_joint_timing", False) else None
        prep["binned"] = self.moving_bin(prep)
        return prep

    def moving_timing_data(self, epochs):
        """Measured planet offsets of the epochs for the joint planet-timing term: dict(y, w, n, minv, xwy) or None.
        y = ttvs (days), w = 1 / precision^2 (precisions missing or non-positive take the median of the others),
        n = epoch numbers, X = [1, n]: the offset and slope the term leaves out."""
        ttvs = np.asarray(getattr(self, "ttvs", []) or [], float)
        if len(ttvs) != len(epochs) or len(ttvs) < self.MOVING_TIMING_MIN_EPOCHS or not np.all(np.isfinite(ttvs)):
            return None
        prec = np.array([np.nan if v is None else float(v) for v in (getattr(self, "ttv_precisions", None) or [None] * len(ttvs))], float)
        if len(prec) != len(ttvs):
            prec = np.full(len(ttvs), np.nan)
        good = np.isfinite(prec) & (prec > 0)
        if not np.any(good):
            return None
        prec[~good] = np.median(prec[good])
        w = 1.0 / prec ** 2
        n = np.round((np.asarray(epochs, float) - self.planet_t0) / self.planet_period)
        X = np.column_stack([np.ones_like(n), n])
        minv = np.linalg.pinv(X.T @ (X * w[:, None]))
        return {"y": ttvs, "w": w, "n": n, "minv": minv, "xwy": X.T @ (w * ttvs)}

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

    def moving_bin(self, prep):
        """Weighted bins of moving_rank_bin days within each epoch, for ranking the periods (None when binning would
        not reduce the points by a third)."""
        width = float(getattr(self, "moving_rank_bin", 0.0) or 0.0)
        if width <= 0 or prep["local"].shape[1] > 0:  # binned ranking only with the shared planet design
            return None
        key = prep["epoch_of"].astype(np.int64) * 10 ** 7 + np.floor(prep["dt"] / width).astype(np.int64)
        unique, inverse = np.unique(key, return_inverse=True)
        if len(unique) > 2 * len(key) / 3:
            return None
        w = prep["weights"]
        wsum = np.bincount(inverse, weights=w)

        def mean(values):
            return np.bincount(inverse, weights=w * values) / wsum

        design = np.column_stack([mean(prep["design"][:, j]) for j in range(prep["design"].shape[1])])
        residual = mean(prep["residual"])
        normal_inverse = np.linalg.pinv(design.T @ (design * wsum[:, None]))
        right = design.T @ (wsum * residual)
        binned = dict(prep)
        binned.update(epoch_of=(unique // 10 ** 7).astype(np.int64), dt=mean(prep["dt"]), weights=wsum,
                      residual=residual, design=design, shared=np.ascontiguousarray(design),
                      local=np.zeros((len(design), 0)), t0_column=mean(prep["t0_column"]),
                      normal_inverse=normal_inverse, right=right)
        binned.pop("binned", None)
        return binned

    def moving_phase_count(self, tau):
        """Phases of the moving grid for a moon offset tau (days): moving_phases, raised (powers of 2, at most
        moving_max_phases) so that one phase step moves the moon by at most a quarter of the transit duration,
        2 pi tau / N <= T14 / 4, when moving_adaptive_phases is set."""
        base = int(self.moving_phases)
        if not getattr(self, "moving_adaptive_phases", False) or self.planet_duration <= 0:
            return np.full(np.shape(tau), base, dtype=np.int64)
        need = 8 * np.pi * np.asarray(tau, float) / float(self.planet_duration)
        count = 2 ** np.ceil(np.log2(np.maximum(need, 1.0)))
        return np.clip(count, base, max(base, int(getattr(self, "moving_max_phases", 128)))).astype(np.int64)

    def moving_grid(self, max_period, tau_widest=None):
        """Return the moving-search periods from the shortest moon period to max_period, and the base phases.

        The period step is P / (N baseline), N the phase count of that period (moving_phase_count, with the moon
        offset scaled as tau ~ P^(2/3) from tau_widest at max_period), so the phase drift over the baseline stays
        within one phase step."""
        phases = int(self.moving_phases)
        min_period = self.compute_min_moon_period(self.max_moon_density, float(np.max(self.planet_mass_grid)),
                                                  self.planet_radius, self.max_radius)
        epochs = self.moving_epochs()
        baseline = float(epochs[-1] - epochs[0]) if len(epochs) > 1 else 0.0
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

    def moving_gain(self, prep, moon, wobble):
        """Chi-squared gain of the moon and wobble columns (rows: hypotheses) within their bounds, and the amplitudes."""
        w, r, design, inv, right = prep["weights"], prep["residual"], prep["design"], prep["normal_inverse"], prep["right"]
        cross_moon = (moon * w) @ design            # (H, 4)
        cross_wob = (wobble * w) @ design
        m00 = np.sum(w * moon * moon, axis=1) - np.einsum("ij,jk,ik->i", cross_moon, inv, cross_moon)
        m11 = np.sum(w * wobble * wobble, axis=1) - np.einsum("ij,jk,ik->i", cross_wob, inv, cross_wob)
        m01 = np.sum(w * moon * wobble, axis=1) - np.einsum("ij,jk,ik->i", cross_moon, inv, cross_wob)
        v0 = (moon * w) @ r - cross_moon @ inv @ right
        v1 = (wobble * w) @ r - cross_wob @ inv @ right
        a_max, q_max = prep["k2_max"], prep["q_max"]

        def gain(a, q):
            return 2 * (a * v0 + q * v1) - (a * a * m00 + 2 * a * q * m01 + q * q * m11)

        q_per = prep["q_per_k15"]

        def coupled(a, q):
            """Clip a to its bounds and q to the wobble the moon of amplitude a can cause; refit a once."""
            a = np.clip(a, 0, a_max)
            q = np.clip(q, 0, np.minimum(q_max, q_per * a ** 1.5))
            a = np.where(m00 > 0, np.clip((v0 - m01 * q) / np.where(m00 > 0, m00, 1), 0, a_max), 0.0)
            q = np.clip(q, 0, np.minimum(q_max, q_per * a ** 1.5))
            return a, q

        with np.errstate(divide="ignore", invalid="ignore"):
            det = m00 * m11 - m01 * m01
            candidates = []
            a_free = np.where(det > 0, (v0 * m11 - v1 * m01) / det, 0.0)
            q_free = np.where(det > 0, (v1 * m00 - v0 * m01) / det, 0.0)
            candidates.append(coupled(a_free, q_free))
            a_only = np.where(m00 > 0, v0 / m00, 0.0)
            candidates.append(coupled(a_only, np.zeros_like(a_only)))
            # the largest wobble the fitted moon allows
            a_c, _ = coupled(a_only, np.zeros_like(a_only))
            candidates.append(coupled(a_c, np.full_like(a_c, np.inf)))
            gains = np.array([np.nan_to_num(gain(a, q), nan=0.0) for a, q in candidates])
        best = np.argmax(gains, axis=0)
        rows = np.arange(gains.shape[1])
        amplitudes = np.array([[candidates[b][0][i], candidates[b][1][i]] for i, b in enumerate(best)])
        return np.maximum(gains[best, rows], 0.0), amplitudes

    def moving_senses(self):
        """The orbital senses searched: +1 prograde, -1 retrograde."""
        senses = getattr(self, "moving_sense", (1, -1))
        return tuple(int(s) for s in senses)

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
        """Per period: (gain, phase index, (R_m/R_*)^2, q) of the best phase, from the compiled kernel."""
        alphas = np.linspace(0, 2 * np.pi, int(phases or self.moving_phases), endpoint=False)
        taus = self.moving_taus(prep, periods) if taus is None else np.asarray(taus, float)
        u1, u2 = prep["u"]
        if self.moving_use_gpu(prep):
            from sherlockpipe.exomoon import moving_gpu
            schur = self.moving_schur(prep)
            try:
                return moving_gpu.scan_kernel_gpu(
                    np.asarray(periods, float), taus, np.cos(alphas), np.sin(alphas),
                    np.asarray(prep["epochs"], float), float(self.planet_t0), prep["epoch_of"], prep["dt"],
                    prep["weights"], prep["residual"], prep["shared"], prep["local"], prep["t0_column"],
                    float(prep["speed"]), float(prep["impact"]), float(u1), float(u2), float(1 - u1 / 3 - u2 / 6),
                    float(prep["k2_max"]), float(prep["q_max"]), float(prep["q_per_k15"]), float(sense), schur[1],
                    schur[2], schur[3], schur[4])
            except Exception as error:
                # A GPU error (for example a CUDA context that cannot be created while other processes start theirs,
                # seen under WSL with 8 searches at once) must not lose the search: this process continues on the
                # CPU kernel, which gives the same results.
                moving_gpu.disable(f"{type(error).__name__}: {error}")
                logging.warning("Moving scan on the GPU failed (%s); this process continues on the CPU", error)
        return _scan_kernel(
            np.asarray(periods, float), taus, np.cos(alphas), np.sin(alphas), np.asarray(prep["epochs"], float),
            float(self.planet_t0), np.asarray(prep["epoch_of"], np.int64), np.ascontiguousarray(prep["dt"]),
            np.ascontiguousarray(prep["weights"]), np.ascontiguousarray(prep["residual"]),
            np.ascontiguousarray(prep["shared"]), np.ascontiguousarray(prep["local"]),
            np.ascontiguousarray(prep["t0_column"]), prep["normal_inverse"],
            prep["right"], float(prep["speed"]), float(prep["impact"]), float(u1), float(u2),
            float(1 - u1 / 3 - u2 / 6), float(prep["k2_max"]), float(prep["q_max"]), float(prep["q_per_k15"]),
            float(sense), *self.moving_timing_arrays(prep), *self.moving_schur(prep))

    def moving_use_gpu(self, prep=None):
        """Whether the scan runs on the GPU (`moving_gpu`): moving_device 'gpu' or 'auto', numba-cuda with a GPU, and
        a design the GPU kernel handles (one per-epoch column with the block projection, no joint timing term). With
        'gpu' and no usable GPU the CPU kernel runs and the reason is logged once."""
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
        if prep is None:
            return True
        return bool(self.moving_schur(prep)[0]) and prep["local"].shape[1] == 1 and not prep.get("timing")

    def moving_schur(self, prep):
        """(use_schur, S^-1, B, d^-1, N^-1 right) of the planet design N = [[A, B], [B^T, D]] (shared columns, one
        per-epoch column, D diagonal) for the block projection of `_scan_kernel`, cached in prep; use_schur False
        (dense projection with normal_inverse) for any other design or moving_schur False. A zero diagonal (an epoch
        column with no weight) takes d^-1 = 0, as the pseudo-inverse does."""
        cached = prep.get("_schur")
        if cached is not None:
            return cached
        shared, local = prep["shared"], prep["local"]
        n_s, n_e = shared.shape[1], len(prep["epochs"])
        inv_right = np.ascontiguousarray(prep["normal_inverse"] @ prep["right"])
        if local.shape[1] != 1 or not getattr(self, "moving_schur_projection", True):
            result = (False, np.zeros((n_s, n_s)), np.zeros((n_s, max(n_e, 1))), np.zeros(max(n_e, 1)), inv_right)
        else:
            w, epoch_of, col = prep["weights"], np.asarray(prep["epoch_of"], np.int64), local[:, 0]
            a = shared.T @ (shared * w[:, None])
            b = np.zeros((n_s, n_e))
            for c in range(n_s):
                b[c] = np.bincount(epoch_of, weights=w * shared[:, c] * col, minlength=n_e)
            d = np.bincount(epoch_of, weights=w * col * col, minlength=n_e)
            scale = np.max(np.abs(d)) if len(d) else 0.0
            d_inv = np.where(d > 1e-12 * scale, 1.0 / np.where(d > 1e-12 * scale, d, 1.0), 0.0)
            s_inv = np.linalg.pinv(a - (b * d_inv) @ b.T)
            result = (True, np.ascontiguousarray(s_inv), np.ascontiguousarray(b), np.ascontiguousarray(d_inv), inv_right)
        prep["_schur"] = result
        return result

    def moving_timing_arrays(self, prep):
        """Kernel arguments of the joint planet-timing term: (on, weights, offsets, epoch numbers, (X^T W X)^-1,
        X^T W y, scale); off (zeros) without moving_joint_timing or measured mid-times."""
        n_e = len(prep["epochs"]); t = prep.get("timing")
        if not t:
            return 0, np.zeros(n_e), np.zeros(n_e), np.zeros(n_e), np.zeros((2, 2)), np.zeros(2), 0.0
        noise = float(getattr(self, "red_noise_factor", 1.0) or 1.0)
        return 1, t["w"], t["y"], t["n"], t["minv"], t["xwy"], noise * noise

    def moving_timing_gain(self, prep, period, alphas, sense, amps_a, tau):
        """Joint planet-timing gain of hypotheses (period, each alpha, sense) with photometric amplitudes amps_a: the
        chi-squared improvement of the measured planet offsets by the wobble pattern -cos(alpha + sense phase_e), after
        an offset and a slope, with amplitude q tau, 0 <= q <= min(q_max, q_per a^1.5) (a moon that barely dims the
        star cannot move its planet much). In photometric gain units (times the red-noise factor squared), so the
        joint SNR is sqrt(photometric gain + timing gain) / beta. Zeros when the term is off (numpy reference of the
        kernel)."""
        on, t_w, t_y, t_n, t_minv, t_xwy, scale = self.moving_timing_arrays(prep)
        alphas = np.asarray(alphas, float); amps_a = np.asarray(amps_a, float)
        if not on:
            return np.zeros(len(alphas))
        phase = ((np.asarray(prep["epochs"], float) - self.planet_t0) % period) / period * 2 * np.pi
        pat = -np.cos(alphas[:, None] + sense * phase[None, :])
        wp = pat * t_w[None, :]
        xp = np.column_stack([wp.sum(axis=1), (wp * t_n[None, :]).sum(axis=1)])
        m_t = (wp * pat).sum(axis=1) - np.einsum("ij,jk,ik->i", xp, t_minv, xp)
        v_t = (wp * t_y[None, :]).sum(axis=1) - xp @ (t_minv @ t_xwy)
        amp_max = np.minimum(prep["q_max"], prep["q_per_k15"] * np.clip(amps_a, 0, None) ** 1.5) * tau
        ok = (m_t > 0) & (v_t > 0)
        amp = np.where(ok, np.minimum(v_t / np.where(m_t > 0, m_t, 1), amp_max), 0.0)
        return np.where(ok, scale * (2 * amp * v_t - amp * amp * m_t), 0.0)

    def moving_scan_periods(self, prep, periods):
        """Best hypothesis over the given periods (all phases): dict or None (compiled kernel, same model as
        `moving_scan_periods_numpy`)."""
        if njit is None or getattr(self, "moving_numpy", False):
            return self.moving_scan_periods_numpy(prep, periods)
        best = None
        for sense in self.moving_senses():
            searched = self.moving_sense_periods(prep, periods, sense)
            if len(searched) == 0:
                continue
            taus = self.moving_taus(prep, searched)
            counts = self.moving_phase_count(taus)
            for count in np.unique(counts):
                group = counts == count
                alphas = np.linspace(0, 2 * np.pi, int(count), endpoint=False)
                gains, alpha_index, amps_a, amps_q = self.moving_kernel_arrays(prep, searched[group], sense, count,
                                                                               taus[group])
                k = int(np.argmax(gains))
                if best is None or gains[k] > best["gain"]:
                    best = {"gain": float(gains[k]), "period": float(searched[group][k]),
                            "alpha": float(alphas[alpha_index[k]]), "k2": float(amps_a[k]), "q": float(amps_q[k]),
                            "sense": int(sense)}
        return best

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

    def moving_scan_periods_numpy(self, prep, periods):
        """Best hypothesis over the given periods (all phases): dict or None (numpy reference path)."""
        u1, u2 = prep["u"]
        i_norm = 1 - u1 / 3 - u2 / 6
        epochs, epoch_of, dt = prep["epochs"], prep["epoch_of"], prep["dt"]
        speed, impact = prep["speed"], prep["impact"]
        best = None
        for period, sense in ((p, s) for s in self.moving_senses() for p in self.moving_sense_periods(prep, periods, s)):
            si = self.search_input(period, 0.0, self.planet_mass, prep["max_period"], self.planet_impact_param)
            tau = self.compute_moon_ts(0.0, si.half_moon_orbit_transit_duration, si.half_moon_transit_duration)
            alphas = np.linspace(0, 2 * np.pi, int(self.moving_phase_count(tau)), endpoint=False)
            phase_e = (((epochs - self.planet_t0) % period) / period) * 2 * np.pi
            phase = alphas[:, None] + sense * (phase_e[epoch_of] + 2 * np.pi * dt / period)[None, :]
            cosine = np.cos(phase)
            x = speed * (dt[None, :] - tau * cosine)
            r2 = x * x + impact * impact
            mu = np.sqrt(np.clip(1 - r2, 0, 1))
            moon = np.where(r2 < 1, -(1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) / i_norm, 0.0)
            wobble = -prep["t0_column"][None, :] * tau * cosine
            gains, amplitudes = self.moving_gain(prep, moon, wobble)
            gains = gains + self.moving_timing_gain(prep, period, alphas, sense, amplitudes[:, 0], tau)
            index = int(np.argmax(gains))
            if best is None or gains[index] > best["gain"]:
                best = {"gain": float(gains[index]), "period": float(period), "alpha": float(alphas[index]),
                        "k2": float(amplitudes[index][0]), "q": float(amplitudes[index][1]), "sense": int(sense)}
        return best

    def moving_scan(self, prep):
        """Search the moving-moon grid; return {snr, period, alpha, k2, q, hypotheses, periods} or None.

        With cpus > 1 outside a worker process the periods are split in chunks over a Pool (the result is the same).
        """
        if prep is None:
            return None
        periods, alphas = self.moving_grid(prep["max_period"], prep.get("tau_widest"))
        if len(periods) == 0:
            return None
        cpus = int(getattr(self, "cpus", 1) or 1)
        parallel = cpus > 1 and not multiprocessing.current_process().daemon and len(periods) > 4 * cpus \
            and not self.moving_use_gpu(prep)  # the GPU takes the whole grid in one call
        binned = prep.get("binned") if njit is not None and not getattr(self, "moving_numpy", False) else None
        ranked = None
        if binned is not None:
            # Rank the periods on the binned curve, then score the best moving_exact_periods exactly.
            if parallel:
                chunks = [chunk for chunk in np.array_split(periods, 8 * cpus) if len(chunk)]
                with Pool(processes=cpus, initializer=_set_moving_worker, initargs=(self, binned)) as pool:
                    rank_gains = np.concatenate(pool.map(_moving_rank_chunk, chunks))
            else:
                rank_gains = self.moving_kernel_arrays(binned, periods)[0]
            keep = np.sort(np.argsort(rank_gains)[::-1][:int(self.moving_exact_periods)])
            ranked = len(keep)
            periods_exact = periods[keep]
        else:
            periods_exact = periods
        if parallel and len(periods_exact) > 4 * cpus:
            chunks = [chunk for chunk in np.array_split(periods_exact, 8 * cpus) if len(chunk)]
            with Pool(processes=cpus, initializer=_set_moving_worker, initargs=(self, prep)) as pool:
                results = pool.map(_moving_chunk, chunks)
        else:
            results = [self.moving_scan_periods(prep, periods_exact)]
        results = [r for r in results if r is not None]
        if not results:
            return None
        best = max(results, key=lambda r: r["gain"])
        noise = float(getattr(self, "red_noise_factor", 1.0) or 1.0)
        best["snr"] = float(np.sqrt(max(best.pop("gain"), 0.0))) / noise
        counts = {sense: self.moving_phase_count(self.moving_taus(prep, self.moving_sense_periods(prep, periods, sense)))
                  for sense in self.moving_senses()}
        best["hypotheses"] = int(sum(int(np.sum(c)) for c in counts.values()))
        phase_range = (int(min(np.min(c) for c in counts.values() if len(c))),
                       int(max(np.max(c) for c in counts.values() if len(c))))
        best["retrograde_periods"] = int(len(self.moving_sense_periods(prep, periods, -1))) if -1 in self.moving_senses() else 0
        best["periods"] = int(len(periods))
        best["period_range"] = [float(periods[0]), float(periods[-1])]
        best["exact_periods"] = int(len(periods) if ranked is None else ranked)
        logging.info("Moving-moon search: %d periods x %d-%d phases x %d senses (%d hypotheses), best SNR %.2f at "
                     "P=%.4f d, alpha=%.3f rad, %s ((R_m/R_*)^2 %.2e, q %.3g)", len(periods), phase_range[0],
                     phase_range[1], len(self.moving_senses()), best["hypotheses"],
                     best["snr"], best["period"], best["alpha"],
                     "retrograde" if best.get("sense", 1) < 0 else "prograde", best["k2"], best["q"])
        return best

    def moving_spectrum(self, prep):
        """Best moving-moon SNR at every period of the grid (all phases and searched senses): (periods, snr) or None.

        The figure and report spectrum of the detection statistic. `moving_scan` ranks the periods on the binned
        curve and scores only the best exactly; this scores every period exactly once, the cost of one more scan,
        so the search runs it only when it draws figures or a report. Periods a sense does not search keep the
        best of the other sense; NaN where none is searched.
        """
        if prep is None:
            return None
        periods, _ = self.moving_grid(prep["max_period"], prep.get("tau_widest"))
        if len(periods) == 0:
            return None
        gains = np.full(len(periods), -np.inf)
        for sense in self.moving_senses():
            searched = self.moving_sense_periods(prep, periods, sense)
            if len(searched) == 0:
                continue
            index = np.searchsorted(periods, searched)
            taus = self.moving_taus(prep, searched)
            counts = self.moving_phase_count(taus)
            for count in np.unique(counts):
                group = counts == count
                if njit is None or getattr(self, "moving_numpy", False):
                    values = np.array([self.moving_scan_periods_numpy(prep, searched[group][k:k + 1])["gain"]
                                       for k in range(int(np.sum(group)))])
                else:
                    values = self.moving_kernel_arrays(prep, searched[group], sense, count, taus[group])[0]
                gains[index[group]] = np.maximum(gains[index[group]], values)
        noise = float(getattr(self, "red_noise_factor", 1.0) or 1.0)
        snr = np.where(np.isfinite(gains), np.sqrt(np.clip(gains, 0.0, None)) / noise, np.nan)
        return np.asarray(periods, float), snr

    MOVING_TIMING_MIN_EPOCHS = 5   # fewest measured mid-times for the planet-timing check

    def moving_timing_check(self, result, candidates=None):
        """Does the moving-moon hypothesis predict the measured planet timing? dict or None.

        The search takes the moon from the photometry alone: each planet sits at its measured mid-time, so the
        barycentre wobble of a heavy moon is absorbed by the timing (sampled once per planet orbit it looks like a
        smooth variation, which a timing model also absorbs), and a timing variation from another planet cannot
        choose the moon. This check then asks whether the moon found predicts that timing: the planet offset of
        the wobble column, -q tau cos(alpha + sense phase_e), phase_e = 2 pi ((T_e - t0) mod P) / P, gives the
        per-epoch pattern p_e = -cos(alpha + sense phase_e); r2 is the share of the measured offsets' variance,
        after an offset and a slope, that p_e explains with a positive amplitude (0 otherwise). p is the rank of r2
        among moving_timing_draws random hypotheses (P log-uniform over the searched range, alpha uniform, the
        searched senses) on the same times, so a moon unrelated to the timing (noise, another planet) gives p
        uniform whatever the timing: calibrated by construction, without nulls.

        With candidates (the strongest photometric hypotheses, `moving_top_hypotheses`, the best first), the timing
        may choose among them: each gets its own p, the best keeps half of the weight and the others share the
        other half, so the weighted p_i / w_i is a valid (weighted Bonferroni) probability; the candidate with the
        smallest one is `selected`. The photometry still proposes every candidate, so a timing variation from
        another planet cannot create a moon, only pick among moons the light curve shows.

        Parameters
        ----------
        result : dict or None
            The moving-moon result (period, alpha, sense, period_range).
        candidates : list of dict, optional
            Photometric hypotheses (period, alpha, sense, snr, ...), the best first.

        Returns
        -------
        dict or None
            {r2, p, epochs, amplitude_minutes, draws} for the best hypothesis, and with candidates
            selected = {index, period, alpha, sense, snr, k2, q, tau, r2, p, p_weighted, candidates}; None without a
            result or with fewer than MOVING_TIMING_MIN_EPOCHS measured mid-times.
        """
        if result is None or not np.isfinite(result.get("snr", np.nan)):
            return None
        ttvs = np.asarray(getattr(self, "ttvs", []) or [], dtype=float)
        epochs = self.moving_epochs()
        if len(ttvs) != len(epochs) or len(ttvs) < self.MOVING_TIMING_MIN_EPOCHS or not np.all(np.isfinite(ttvs)):
            return None
        numbers = np.round((epochs - self.planet_t0) / self.planet_period)
        base = np.column_stack([np.ones_like(numbers), numbers])
        residual0 = ttvs - base @ np.linalg.lstsq(base, ttvs, rcond=None)[0]
        total = float(np.sum(residual0 ** 2))
        if total <= 0:
            return None
        projector = np.eye(len(ttvs)) - base @ np.linalg.pinv(base)

        def explained(patterns):
            """r2 and amplitude of each pattern (rows) after the offset and slope; 0 for a negative amplitude."""
            q = patterns @ projector                      # patterns orthogonal to offset and slope
            norm = np.sum(q * q, axis=1)
            amplitude = np.where(norm > 0, (q @ residual0) / np.where(norm > 0, norm, 1), 0.0)
            r2 = np.where(amplitude > 0, amplitude ** 2 * norm / total, 0.0)
            return r2, amplitude

        def patterns(periods, alphas, senses):
            phase = ((epochs[None, :] - self.planet_t0) % periods[:, None]) / periods[:, None] * 2 * np.pi
            return -np.cos(alphas[:, None] + senses[:, None] * phase)

        r2, amplitude = explained(patterns(np.array([result["period"]]), np.array([result["alpha"]]),
                                           np.array([result.get("sense", 1)], dtype=float)))
        r2, amplitude = float(r2[0]), float(amplitude[0])
        low, high = result.get("period_range") or (result["period"], result["period"])
        draws = int(getattr(self, "moving_timing_draws", 4000))
        rng = np.random.default_rng(0 if self.null_seed is None else self.null_seed)
        periods = np.exp(rng.uniform(np.log(low), np.log(max(high, low * (1 + 1e-9))), draws))
        senses = rng.choice(np.asarray(self.moving_senses(), dtype=float), draws)
        random_r2 = explained(patterns(periods, rng.uniform(0, 2 * np.pi, draws), senses))[0]
        p = float((1 + np.sum(random_r2 >= r2)) / (draws + 1)) if r2 > 0 else 1.0
        check = {"r2": r2, "p": p, "epochs": int(len(ttvs)), "amplitude_minutes": amplitude * 1440, "draws": draws}
        if candidates:
            hyps = [dict(result)] + [dict(c) for c in candidates
                                     if abs(c["period"] / result["period"] - 1) > 1e-9 or c["alpha"] != result["alpha"]]
            c_r2, c_amp = explained(patterns(np.array([h["period"] for h in hyps], float),
                                             np.array([h["alpha"] for h in hyps], float),
                                             np.array([h.get("sense", 1) for h in hyps], float)))
            c_p = np.array([(1 + np.sum(random_r2 >= v)) / (draws + 1) if v > 0 else 1.0 for v in c_r2])
            n = len(hyps)
            weights = np.array([1.0] if n == 1 else [0.5] + [0.5 / (n - 1)] * (n - 1))
            weighted = np.minimum(1.0, c_p / weights)
            index = int(np.argmin(weighted))
            chosen = hyps[index]
            check["selected"] = {"index": index, "period": float(chosen["period"]), "alpha": float(chosen["alpha"]),
                                 "sense": int(chosen.get("sense", 1)), "snr": float(chosen.get("snr", np.nan)),
                                 "k2": chosen.get("k2"), "q": chosen.get("q"), "tau": chosen.get("tau"),
                                 "r2": float(c_r2[index]), "p": float(c_p[index]), "p_weighted": float(weighted[index]),
                                 "amplitude_minutes": float(c_amp[index] * 1440), "candidates": n}
            logging.info("Planet-timing check over %d photometric hypotheses: the timing selects number %d (P=%.4f d, "
                         "SNR %.2f), which explains %.0f %% of the timing variance, weighted p = %.3g", n, index + 1,
                         chosen["period"], check["selected"]["snr"], 100 * c_r2[index], weighted[index])
        logging.info("Planet-timing check of the moving-moon hypothesis: it explains %.0f %% of the timing variance "
                     "of %d epochs (wobble amplitude %.1f min), p = %.3g against %d random hypotheses",
                     100 * r2, len(ttvs), amplitude * 1440, p, draws)
        return check

    def moving_top_hypotheses(self, prep, count):
        """The count strongest photometric hypotheses at distinct periods: list of dicts, strongest first.

        Every period of the grid is scored with its best phase (one more pass of the compiled kernel, done once for
        the observed search, not for the nulls); a hypothesis is kept where its gain is a local maximum along the
        period grid of its sense, so neighbouring periods of one peak count once.
        """
        if prep is None or count < 1 or njit is None:
            return []
        periods, _ = self.moving_grid(prep["max_period"], prep.get("tau_widest"))
        noise = float(getattr(self, "red_noise_factor", 1.0) or 1.0)
        found = []
        for sense in self.moving_senses():
            searched = self.moving_sense_periods(prep, periods, sense)
            if len(searched) < 3:
                continue
            taus = self.moving_taus(prep, searched)
            counts = self.moving_phase_count(taus)
            gains = np.zeros(len(searched)); alpha = np.zeros(len(searched)); k2 = np.zeros(len(searched))
            q = np.zeros(len(searched))
            for phase_count in np.unique(counts):
                group = counts == phase_count
                g, a_index, amps_a, amps_q = self.moving_kernel_arrays(prep, searched[group], sense, phase_count,
                                                                       taus[group])
                gains[group] = g
                alpha[group] = np.linspace(0, 2 * np.pi, int(phase_count), endpoint=False)[a_index]
                k2[group], q[group] = amps_a, amps_q
            peak = np.r_[gains[0] > gains[1], (gains[1:-1] >= gains[:-2]) & (gains[1:-1] >= gains[2:]),
                         gains[-1] > gains[-2]] & (gains > 0)
            for i in np.flatnonzero(peak):
                found.append({"period": float(searched[i]), "alpha": float(alpha[i]), "sense": int(sense),
                              "snr": float(np.sqrt(gains[i])) / noise, "k2": float(k2[i]), "q": float(q[i]),
                              "tau": float(taus[i])})
        found.sort(key=lambda h: -h["snr"])
        return found[:int(count)]
