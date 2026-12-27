"""The moving-moon search on one CPU core: the best SNR of a null search without the exact score of every hypothesis,
and a vectorised version of the exact scan.

`best_gain` (null and scrambled searches, which only need their best hypothesis) works in three steps:

1. every hypothesis is scored from tables of the per-epoch sums over the moon phase, filled at a few periods and
   interpolated between them (single precision, 1-min points gathered in bins of T14 / BINS_PER_TRANSIT);
2. the hypotheses close to the best are scored again point by point, still in single precision, without tables or bins;
3. the few finalists get the exact score, in double precision, which is the one returned.

How close is "close to the best" is measured in each search: a fixed fraction of the best gain, or a multiple of the
largest errors seen among the hypotheses scored both ways, whichever is larger, and never fewer than TABLE_LEAST
hypotheses. A moon that the planet hides in every transit gets a wider margin (HIDDEN_MARGIN). The value returned is therefore an exact score; the only approximation is which hypotheses are scored, and
a wrong choice could only miss the maximum.

`exact_scan` is the scan of the real search: the model and results of `moving._scan_kernel` up to rounding, in loops the
compiler turns into vector instructions, summing only the points where the moon of the hypothesis can be on the star.
"""
import numpy as np

from sherlockpipe.exomoon.moving import _bounded_best

try:
    from numba import njit
except ImportError:
    njit = None

BINS_PER_TRANSIT = 100
MONOTONIC = 0.9     # largest moon-to-planet sky speed for which the elements the moon covers are one run
GOLDEN_STEPS = 16
MIN_TABLE_PHASES = 64    # and at least this many phases, for moons close to their planet
TABLE_STEP = 0.04    # largest displacement of the moon between table entries, in units of T14


def _curve_gain(a, q_per, m00, m11, m01, v0, v1):
    q = q_per * a * np.sqrt(a)
    return 2 * (a * v0 + q * v1) - (a * a * m00 + 2 * a * q * m01 + q * q * m11)


def _gain(a, q, m00, m11, m01, v0, v1):
    return 2 * (a * v0 + q * v1) - (a * a * m00 + 2 * a * q * m01 + q * q * m11)


def _bounded_gain(m00, m11, m01, v0, v1, a_max, q_max, q_per, floor):
    """The gain of `moving._bounded_best`. An unconstrained optimum inside the bounds is the maximum, and one below
    floor bounds the result from above: its value is returned without looking at the edges."""
    if not (a_max > 0):
        return 0.0
    det = m00 * m11 - m01 * m01
    if m00 > 0 and det > 1e-9 * m00 * m11:
        a = (v0 * m11 - v1 * m01) / det
        q = (v1 * m00 - v0 * m01) / det
        free = a * v0 + q * v1
        if free < floor or (0.0 <= a <= a_max and 0.0 <= q <= min(q_max, q_per * a * np.sqrt(max(a, 0.0)))):
            return max(free, 0.0)
    best = 0.0
    if m00 > 0:
        a = min(max(v0 / m00, 0.0), a_max)
    else:
        a = a_max if v0 > 0 else 0.0
    best = max(best, _gain(a, 0.0, m00, m11, m01, v0, v1))
    cap = min(q_max, q_per * a_max * np.sqrt(a_max))
    if cap > 0:
        slope = v1 - m01 * a_max
        if m11 > 0:
            q = min(max(slope / m11, 0.0), cap)
        else:
            q = cap if slope > 0 else 0.0
        best = max(best, _gain(a_max, q, m00, m11, m01, v0, v1))
    if not (q_per > 0 and q_max > 0):
        return best
    a_c = (q_max / q_per) ** (2.0 / 3.0)
    if a_c < a_max:
        if m00 > 0:
            a = min(max((v0 - m01 * q_max) / m00, a_c), a_max)
        else:
            a = a_max if v0 - m01 * q_max > 0 else a_c
        best = max(best, _gain(a, q_max, m00, m11, m01, v0, v1))
    a_hi = min(a_c, a_max)
    k_best, h_best = 0, -1e300
    for k in range(25):
        h = _curve_gain(a_hi * k / 24, q_per, m00, m11, m01, v0, v1)
        if h > h_best:
            k_best, h_best = k, h
    best = max(best, h_best)
    lo, hi = a_hi * max(k_best - 1, 0) / 24, a_hi * min(k_best + 1, 24) / 24
    ratio = 0.6180339887498949
    x1, x2 = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    h1, h2 = _curve_gain(x1, q_per, m00, m11, m01, v0, v1), _curve_gain(x2, q_per, m00, m11, m01, v0, v1)
    for _ in range(GOLDEN_STEPS):
        if h1 < h2:
            lo, x1, h1 = x1, x2, h2
            x2 = lo + ratio * (hi - lo)
            h2 = _curve_gain(x2, q_per, m00, m11, m01, v0, v1)
        else:
            hi, x2, h2 = x2, x1, h1
            x1 = hi - ratio * (hi - lo)
            h1 = _curve_gain(x1, q_per, m00, m11, m01, v0, v1)
    return max(best, h1, h2)


def _cos_sin(omega, d, c_out, s_out):
    """cos and sin of omega d in the precision of the output, with polynomials on [-pi/4, pi/4] that the compiler turns
    into vector instructions (errors about 1e-7 and 1e-15; double precision with the fdlibm coefficients)."""
    if c_out.itemsize == 8:
        for i in range(len(d)):
            x = omega * d[i]
            n = np.floor(x * 0.6366197723675814 + 0.5)
            y = (x - n * 1.57079632673412561417) - n * 6.07710050650619224932e-11
            k = np.int64(n) & 3
            z = y * y
            s = y + y * z * (-1.66666666666666324348e-01 + z * (8.33333333332248946124e-03 + z * (
                -1.98412698298579493134e-04 + z * (2.75573137070700676789e-06 + z * (
                    -2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))))
            c = 1.0 - 0.5 * z + z * z * (4.16666666666666019037e-02 + z * (-1.38888888888741095749e-03 + z * (
                2.48015872894767294178e-05 + z * (-2.75573143513906633035e-07 + z * (
                    2.08757232129817482790e-09 - z * 1.13596475577881948265e-11)))))
            odd = np.float64(k & 1)
            c_out[i] = (c + odd * (s - c)) * (1.0 - 2.0 * np.float64(((k + 1) >> 1) & 1))
            s_out[i] = (s + odd * (c - s)) * (1.0 - 2.0 * np.float64(k >> 1))
        return
    f4 = np.float32
    one, half = f4(1.0), f4(0.5)
    for i in range(len(d)):
        # the reduction is done in double: omega d reaches hundreds of radians at the shortest periods
        x = omega * d[i]
        n = np.floor(x * 0.6366197723675814 + 0.5)
        y = f4(x - n * 1.5707963267948966)
        k = np.int32(n) & np.int32(3)
        z = y * y
        s = y * (one + z * (f4(-1.6666654611e-1) + z * (f4(8.3321608736e-3) - z * f4(1.9515295891e-4))))
        c = one - half * z + z * z * (f4(4.166664568298827e-2) + z * (f4(-1.388731625493765e-3)
                                                                       + z * f4(2.443315711809948e-5)))
        odd = f4(k & 1)
        cc = c + odd * (s - c)
        ss = s + odd * (c - s)
        c_out[i] = cc * (one - f4(2.0) * f4(((k + 1) >> 1) & 1))
        s_out[i] = ss * (one - f4(2.0) * f4(k >> 1))


def _shape(dn, cn, sn, cp, sp, tau, speed, room, u1, u2, scale, m):
    """Shape of the moon dip (the m_i of the joint fit) at every element of the slices given, for one phase.

    The loops run over slices from zero: with other index ranges numba guards against negative indices and the
    compiler does not vectorise them (11 times slower)."""
    real = m.dtype.type
    one, zero = real(1.0), real(0.0)
    n = len(m)
    for s in range(dn.shape[0]):
        d, c, z = dn[s], cn[s], sn[s]
        for i in range(n):
            x = speed * (d[i] - tau * (c[i] * cp - z[i] * sp))
            r2 = max(room - x * x, zero)
            g = one - np.sqrt(r2)
            value = (scale if r2 > zero else zero) * (one - g * (u1 + u2 * g))
            m[i] = -value if s == 0 else m[i] - value


def _dot(a, b):
    p = b.dtype.type(0.0)
    for i in range(len(b)):
        p += a[i] * b[i]
    return p


def _dot4(a, b, c, d, m):
    """The sums of a m, b m, c m and d m in one pass."""
    real = m.dtype.type
    p, q, r, s = real(0.0), real(0.0), real(0.0), real(0.0)
    for i in range(len(m)):
        x = m[i]
        p += a[i] * x; q += b[i] * x; r += c[i] * x; s += d[i] * x
    return p, q, r, s


def _dot3(a, b, c):
    p = b.dtype.type(0.0)
    for i in range(len(b)):
        p += a[i] * b[i] * c[i]
    return p


def _turn(c, s, c0, s0, c_out, s_out):
    """cos and sin of the angles (c, s) plus the angle (c0, s0)."""
    for i in range(len(c)):
        ci, si = c[i], s[i]
        c_out[i] = ci * c0 - si * s0
        s_out[i] = si * c0 + ci * s0


def _edge(edge, tau, omega, c0, s0):
    """Root d of d - tau cos(phase + omega d) = edge and a bound of its error (monotonic for tau |omega| < 1)."""
    d = edge + tau * c0
    for _ in range(4):
        cw, sw = np.cos(omega * d), np.sin(omega * d)
        d -= (d - tau * (c0 * cw - s0 * sw) - edge) / (1.0 + tau * omega * (s0 * cw + c0 * sw))
    f = d - tau * (c0 * np.cos(omega * d) - s0 * np.sin(omega * d)) - edge
    return d, abs(f) / (1.0 - tau * abs(omega)) + 1e-6


def _rank_kernel(periods, taus, counts, theta, sense, seg_epoch, seg_start, seg_ns, seg_half, d8, expo, wm, full,
                 ws, wt, tr_lo, tr_hi, q_b, n_e, speed8, b28, u18, u28, i_norm8, a_max, q_max, q_per, shift_max, first, wanted,
                 gains, out, detail, s_inv):
    """Best gain of every period over its phases, every hypothesis evaluated on the elements the moon can cover, in the
    precision of the columns (full). With detail of 3 rows the shared columns come as they are and
    s_inv projects them (else they are whitened), the amplitudes are those of `moving._bounded_best`, and
    detail holds the phase index, (R_m/R_*)^2 and q of the best; with detail of 0 rows, gains below half the best so far
    are upper bounds. The hypothesis of period k and phase j is number first[k] + j: only those with wanted are scored
    (all with wanted empty), and gains, unless empty, takes the gain of each."""
    real = full.dtype.type
    exact, some, each = len(detail) > 0, len(wanted) > 0, len(gains) > 0
    n_l, n_s, n, n_g = full.shape[0] - 1, ws.shape[0], len(d8), len(seg_ns)
    max_ns = 1
    for g in range(n_g):
        max_ns = max(max_ns, seg_ns[g])
    cn = np.zeros((max_ns, n), real); sn = np.zeros((max_ns, n), real); dn = np.zeros((max_ns, n), real)
    for g in range(n_g):
        for s in range(seg_ns[g]):
            for i in range(seg_start[g], seg_start[g + 1]):
                dn[s, i] = d8[i] + expo[i] * ((s + 0.5) / seg_ns[g] - 0.5)
    c_mid = np.zeros(n, real); s_mid = np.zeros(n, real); node = np.zeros(n); m_all = np.zeros(n, real)
    max_j = 1
    for k in range(len(counts)):
        max_j = max(max_j, counts[k])
    smm = np.zeros(max_j); smr = np.zeros(max_j); smw = np.zeros(max_j); qmm = np.zeros(max_j); qmw = np.zeros(max_j)
    tm = np.zeros((n_s, max_j)); xe = np.zeros((n_l, max_j))
    xc = np.zeros(n_l); xs = np.zeros(n_l); tc = np.zeros(n_s); ts = np.zeros(n_s)
    ca = np.zeros(max_j); sa = np.zeros(max_j)
    run0 = np.zeros(max_j, np.int64); run1 = np.zeros(max_j, np.int64)
    speed, u1, u2, room = real(speed8), real(u18), real(u28), real(1.0 - b28)
    reach = 1.0 / speed8
    last_count = -1
    best_all = 0.0
    for k in range(len(periods)):
        tau, n_a = taus[k], counts[k]
        omega = sense * 2 * np.pi / periods[k]
        if n_a != last_count:
            last_count = n_a
            for j in range(n_a):
                ca[j], sa[j] = np.cos(2 * np.pi * j / n_a), np.sin(2 * np.pi * j / n_a)
        one_run = tau * abs(omega) < MONOTONIC and tau > reach
        for j in range(n_a):
            smm[j] = 0.0; smr[j] = 0.0; smw[j] = 0.0; qmm[j] = 0.0; qmw[j] = 0.0
            for a in range(n_s):
                tm[a, j] = 0.0
        wcc = 0.0; wss = 0.0; wcs = 0.0; wcr = 0.0; wsr = 0.0; qcc = 0.0; qss = 0.0; qcs = 0.0
        tc[:] = 0.0; ts[:] = 0.0
        g = 0
        while g < n_g:
            e = seg_epoch[g]
            ce, se = np.cos(theta[k, e]), np.sin(theta[k, e])
            for l in range(n_l):
                xc[l] = 0.0; xs[l] = 0.0
                for j in range(n_a):
                    xe[l, j] = 0.0
            while g < n_g and seg_epoch[g] == e:
                lo, hi = seg_start[g], seg_start[g + 1]
                ns, half = seg_ns[g], seg_half[g]
                far = tau + reach + half
                i0 = lo + np.searchsorted(d8[lo:hi], -far)
                i1 = lo + np.searchsorted(d8[lo:hi], far)
                a0, a1 = tr_lo[g], tr_hi[g]
                # the elements that the moon of each phase can cover, and all of them together
                u0, u1_ = i1, i0
                for j in range(n_a):
                    run0[j], run1[j] = i0, i0
                    if some and not wanted[first[k] + j]:
                        continue
                    run1[j] = i1
                    if one_run and i1 > i0:
                        c0, s0 = ce * ca[j] - se * sa[j], se * ca[j] + ce * sa[j]
                        d, pad = _edge(-reach, tau, omega, c0, s0)
                        run0[j] = i0 + np.searchsorted(d8[i0:i1], d - pad - half)
                        d, pad = _edge(reach, tau, omega, c0, s0)
                        run1[j] = i0 + np.searchsorted(d8[i0:i1], d + pad + half)
                    if run1[j] > run0[j]:
                        u0, u1_ = min(u0, run0[j]), max(u1_, run1[j])
                i0, i1 = u0, max(u0, u1_)
                if a1 > a0:
                    _cos_sin(omega, d8[a0:a1], c_mid[a0:a1], s_mid[a0:a1])
                    _turn(c_mid[a0:a1], s_mid[a0:a1], real(ce), real(se), c_mid[a0:a1], s_mid[a0:a1])
                if i1 > i0:
                    # what the planet transit does not hold already
                    for j0, j1 in ((i0, min(i1, a0)), (max(i0, a1), i1)) if a1 > a0 else ((i0, i1), (i1, i1)):
                        if j1 > j0:
                            _cos_sin(omega, d8[j0:j1], c_mid[j0:j1], s_mid[j0:j1])
                            _turn(c_mid[j0:j1], s_mid[j0:j1], real(ce), real(se), c_mid[j0:j1], s_mid[j0:j1])
                if a1 > a0:   # wobble moments of the elements in the planet transit
                    ct, st = c_mid[a0:a1], s_mid[a0:a1]
                    wcc += _dot3(wt[1, a0:a1], ct, ct); wss += _dot3(wt[1, a0:a1], st, st)
                    wcs += _dot3(wt[1, a0:a1], ct, st)
                    wcr += _dot(wt[2, a0:a1], ct); wsr += _dot(wt[2, a0:a1], st)
                    for l in range(n_l):
                        xc[l] += _dot(wt[3 + l, a0:a1], ct); xs[l] += _dot(wt[3 + l, a0:a1], st)
                    for a in range(n_s):
                        tc[a] += _dot(wt[3 + n_l + a, a0:a1], ct); ts[a] += _dot(wt[3 + n_l + a, a0:a1], st)
                if i1 > i0:
                    for s in range(ns):
                        off = (s + 0.5) / ns - 0.5
                        if off == 0.0:
                            cn[s, i0:i1] = c_mid[i0:i1]
                            sn[s, i0:i1] = s_mid[i0:i1]
                            continue
                        for i in range(i0, i1):
                            node[i] = expo[i] * off
                        _cos_sin(omega, node[i0:i1], cn[s, i0:i1], sn[s, i0:i1])
                        _turn2(cn[s, i0:i1], sn[s, i0:i1], c_mid[i0:i1], s_mid[i0:i1])
                    scale = real(1.0 / (i_norm8 * ns))
                    for j in range(n_a):
                        v0, v1 = run0[j], run1[j]
                        if v1 <= v0:
                            continue
                        m = m_all[v0:v1]
                        _shape(dn[:ns, v0:v1], cn[:ns, v0:v1], sn[:ns, v0:v1], real(ca[j]), real(sa[j]), real(tau), speed, room,
                               u1, u2, scale, m)
                        smm[j] += _dot3(wm[v0:v1], m, m)
                        if n_l == 3:
                            p0, p1, p2, p3 = _dot4(full[0, v0:v1], full[1, v0:v1], full[2, v0:v1], full[3, v0:v1], m)
                            smr[j] += p0; xe[0, j] += p1; xe[1, j] += p2; xe[2, j] += p3
                        else:
                            smr[j] += _dot(full[0, v0:v1], m)
                            for l in range(n_l):
                                xe[l, j] += _dot(full[1 + l, v0:v1], m)
                        z0, z1 = max(v0, a0), min(v1, a1)
                        if z1 > z0:
                            m = m_all[z0:z1]
                            a = 0
                            while a + 4 <= n_s:
                                p0, p1, p2, p3 = _dot4(ws[a, z0:z1], ws[a + 1, z0:z1], ws[a + 2, z0:z1], ws[a + 3, z0:z1], m)
                                tm[a, j] += p0; tm[a + 1, j] += p1; tm[a + 2, j] += p2; tm[a + 3, j] += p3
                                a += 4
                            while a < n_s:
                                tm[a, j] += _dot(ws[a, z0:z1], m)
                                a += 1
                            smw[j] -= tau * (ca[j] * _dot3(wt[0, z0:z1], c_mid[z0:z1], m)
                                             - sa[j] * _dot3(wt[0, z0:z1], s_mid[z0:z1], m))
                g += 1
            for l in range(n_l):
                qcc += xc[l] * xc[l]; qss += xs[l] * xs[l]; qcs += xc[l] * xs[l]
                fc, fs = tau * xc[l], tau * xs[l]
                x = xe[l]
                for a in range(n_s):
                    b = q_b[e, a, l]
                    tc[a] -= b * xc[l]; ts[a] -= b * xs[l]
                    t = tm[a]
                    for j in range(n_a):
                        t[j] -= b * x[j]
                for j in range(n_a):
                    qmm[j] += x[j] * x[j]
                    qmw[j] -= x[j] * (ca[j] * fc - sa[j] * fs)
        if exact:
            for a in range(n_s):
                sc, ss = 0.0, 0.0
                for b in range(n_s):
                    sc += s_inv[a, b] * tc[b]; ss += s_inv[a, b] * ts[b]
                qcc += tc[a] * sc; qss += ts[a] * ss; qcs += tc[a] * ss
                sc *= tau; ss *= tau
                t = tm[a]
                for j in range(n_a):
                    x = 0.0
                    for b in range(n_s):
                        x += s_inv[a, b] * tm[b, j]
                    qmm[j] += t[j] * x
                    qmw[j] -= t[j] * (ca[j] * sc - sa[j] * ss)
        for a in range(0 if exact else n_s):
            qcc += tc[a] * tc[a]; qss += ts[a] * ts[a]; qcs += tc[a] * ts[a]
            fc, fs = tau * tc[a], tau * ts[a]
            t = tm[a]
            for j in range(n_a):
                qmm[j] += t[j] * t[j]
                qmw[j] -= t[j] * (ca[j] * fc - sa[j] * fs)
        q_cap = min(q_max, shift_max / tau) if tau > 0 else q_max
        ucc, uss, ucs = tau * tau * (wcc - qcc), tau * tau * (wss - qss), tau * tau * (wcs - qcs)
        best, floor = 0.0, 0.5 * best_all
        for j in range(n_a):
            if some and not wanted[first[k] + j]:
                continue
            m11 = ca[j] * ca[j] * ucc + sa[j] * sa[j] * uss - 2 * ca[j] * sa[j] * ucs
            v1_ = -tau * (ca[j] * wcr - sa[j] * wsr)
            if exact:
                g_, a_, q_ = _bounded_best(smm[j] - qmm[j], m11, smw[j] - qmw[j], smr[j], v1_, a_max, q_cap, q_per)
                if each:
                    gains[first[k] + j] = g_
                if g_ > best or j == 0:
                    best = g_
                    detail[0, k], detail[1, k], detail[2, k] = j, a_, q_
                continue
            g_ = _bounded_gain(smm[j] - qmm[j], m11, smw[j] - qmw[j], smr[j], v1_, a_max, q_cap, q_per, floor)
            best = max(best, g_)
            if each:
                gains[first[k] + j] = g_
        out[k] = best
        best_all = max(best_all, best)


def _turn2(c, s, c0, s0):
    """Add the angles (c0, s0), one per element, to the angles (c, s), in place."""
    for i in range(len(c)):
        ci, si = c[i], s[i]
        c[i] = ci * c0[i] - si * s0[i]
        s[i] = si * c0[i] + ci * s0[i]


def _fill_table(tau, omega, n_phase, seg_epoch, seg_start, seg_ns, seg_half, d8, expo, dn, wm, full, ws, wt, tr_lo,
                tr_hi, q_b, speed8, u18, u28, room8, i_norm8, linear, square):
    """Contribution of every epoch to the sums of a hypothesis, for n_phase phases of the moon at the epoch.

    linear[epoch, phase] holds what is linear in the moon and wobble columns: their products with the residual (V0, V1)
    and their whitened projections on the shared columns. square[epoch, phase] holds the products of the columns with
    themselves (M00, M01, M11) and with the columns of the next phase, so that `_combine` gets the exact products of a
    column interpolated between two phases: the products interpolated on their own do not match the projections that are
    subtracted from them, and the difference is amplified for a moon close to its planet (20 of 67 in gain on
    KOI-365.01). The last two are M00 before the planet columns are projected out. The first phase is repeated at the end."""
    f4 = np.float32
    n_l, n_s, n, n_g = full.shape[0] - 1, ws.shape[0], len(d8), len(seg_ns)
    c_mid = np.zeros(n, f4); s_mid = np.zeros(n, f4); node = np.zeros(n)
    m_this = np.zeros(n, f4); m_last = np.zeros(n, f4)
    cn = np.zeros((dn.shape[0], n), f4); sn = np.zeros((dn.shape[0], n), f4)
    rows = n_phase + 1
    xe = np.zeros((rows, n_l)); tm = np.zeros((rows, n_s))
    smm = np.zeros(rows); smr = np.zeros(rows); smn = np.zeros(rows); mwc = np.zeros(rows); mws = np.zeros(rows)
    xc = np.zeros(n_l); xs = np.zeros(n_l); tc = np.zeros(n_s); ts = np.zeros(n_s)
    ca = np.zeros(rows); sa = np.zeros(rows)
    for j in range(rows):
        ca[j], sa[j] = np.cos(2 * np.pi * j / n_phase), np.sin(2 * np.pi * j / n_phase)
    speed, u1, u2, room = f4(speed8), f4(u18), f4(u28), f4(room8)
    reach = 1.0 / speed8
    one_run = tau * abs(omega) < MONOTONIC
    linear[:] = f4(0.0); square[:] = 0.0
    g = 0
    while g < n_g:
        e = seg_epoch[g]
        xe[:] = 0.0; tm[:] = 0.0; smm[:] = 0.0; smr[:] = 0.0; smn[:] = 0.0; mwc[:] = 0.0; mws[:] = 0.0
        xc[:] = 0.0; xs[:] = 0.0; tc[:] = 0.0; ts[:] = 0.0
        wcc = 0.0; wss = 0.0; wcs = 0.0; wcr = 0.0; wsr = 0.0
        while g < n_g and seg_epoch[g] == e:
            lo, hi = seg_start[g], seg_start[g + 1]
            ns, half = seg_ns[g], seg_half[g]
            far = tau + reach + half
            i0 = lo + np.searchsorted(d8[lo:hi], -far)
            i1 = lo + np.searchsorted(d8[lo:hi], far)
            a0, a1 = tr_lo[g], tr_hi[g]
            j0, j1 = min(i0, a0), max(i1, a1)
            _cos_sin(omega, d8[j0:j1], c_mid[j0:j1], s_mid[j0:j1])
            if a1 > a0:   # wobble moments of the elements in the planet transit
                ct, st = c_mid[a0:a1], s_mid[a0:a1]
                wcc += _dot3(wt[1, a0:a1], ct, ct); wss += _dot3(wt[1, a0:a1], st, st)
                wcs += _dot3(wt[1, a0:a1], ct, st)
                wcr += _dot(wt[2, a0:a1], ct); wsr += _dot(wt[2, a0:a1], st)
                for l in range(n_l):
                    xc[l] += _dot(wt[3 + l, a0:a1], ct); xs[l] += _dot(wt[3 + l, a0:a1], st)
                for a in range(n_s):
                    tc[a] += _dot(wt[3 + n_l + a, a0:a1], ct); ts[a] += _dot(wt[3 + n_l + a, a0:a1], st)
            if i1 > i0:
                for s in range(ns):
                    off = (s + 0.5) / ns - 0.5
                    if off == 0.0:
                        cn[s, i0:i1] = c_mid[i0:i1]
                        sn[s, i0:i1] = s_mid[i0:i1]
                        continue
                    for i in range(i0, i1):
                        node[i] = expo[i] * off
                    _cos_sin(omega, node[i0:i1], cn[s, i0:i1], sn[s, i0:i1])
                    _turn2(cn[s, i0:i1], sn[s, i0:i1], c_mid[i0:i1], s_mid[i0:i1])
                scale = f4(1.0 / (i_norm8 * ns))
                last0, last1 = i0, i0
                for j in range(rows):
                    v0, v1 = i0, i1
                    if one_run:
                        d, pad = _edge(-reach, tau, omega, ca[j], sa[j])
                        v0 = i0 + np.searchsorted(d8[i0:i1], d - pad - half)
                        d, pad = _edge(reach, tau, omega, ca[j], sa[j])
                        v1 = i0 + np.searchsorted(d8[i0:i1], d + pad + half)
                        if v1 <= v0:
                            last0, last1 = i0, i0
                            continue
                    m = m_this[v0:v1]
                    _shape(dn[:ns, v0:v1], cn[:ns, v0:v1], sn[:ns, v0:v1], f4(ca[j]), f4(sa[j]), f4(tau), speed, room,
                           u1, u2, scale, m)
                    smm[j] += _dot3(wm[v0:v1], m, m)
                    smr[j] += _dot(full[0, v0:v1], m)
                    for l in range(n_l):
                        xe[j, l] += _dot(full[1 + l, v0:v1], m)
                    z0, z1 = max(v0, last0), min(v1, last1)
                    if j > 0 and z1 > z0:
                        smn[j - 1] += _dot3(wm[z0:z1], m_this[z0:z1], m_last[z0:z1])
                    z0, z1 = max(v0, a0), min(v1, a1)
                    if z1 > z0:
                        m = m_this[z0:z1]
                        for a in range(n_s):
                            tm[j, a] += _dot(ws[a, z0:z1], m)
                        mwc[j] += _dot3(wt[0, z0:z1], c_mid[z0:z1], m)
                        mws[j] += _dot3(wt[0, z0:z1], s_mid[z0:z1], m)
                    m_this, m_last = m_last, m_this
                    last0, last1 = v0, v1
            g += 1
        for a in range(n_s):
            for l in range(n_l):
                tc[a] -= q_b[e, a, l] * xc[l]; ts[a] -= q_b[e, a, l] * xs[l]
        for j in range(rows):
            c, s = ca[j], sa[j]
            h = j + 1 if j < n_phase else 1
            cj, sj = ca[h], sa[h]
            m00, m01, n00 = smm[j], -tau * (c * mwc[j] - s * mws[j]), smn[j]
            # moon of this phase with the wobble of the next and the reverse: they enter with the same weight
            n01 = -0.5 * tau * (cj * mwc[j] - sj * mws[j] + c * mwc[h] - s * mws[h])
            m11 = tau * tau * (c * c * wcc + s * s * wss - 2 * c * s * wcs)
            n11 = tau * tau * (c * cj * wcc + s * sj * wss - (c * sj + s * cj) * wcs)
            for l in range(n_l):
                x, y = xe[j, l], -tau * (c * xc[l] - s * xs[l])
                xh, yh = xe[h, l], -tau * (cj * xc[l] - sj * xs[l])
                m00 -= x * x; m01 -= x * y; m11 -= y * y
                n00 -= x * xh; n01 -= 0.5 * (x * yh + xh * y); n11 -= y * yh
            q = square[e, j]
            q[0] = m00; q[1] = m01; q[2] = m11; q[3] = n00; q[4] = n01; q[5] = n11
            q[6] = smm[j]; q[7] = smn[j]
            row = linear[e, j]
            row[0] = smr[j]; row[1] = -tau * (c * wcr - s * wsr)
            for a in range(n_s):
                x = tm[j, a]
                for l in range(n_l):
                    x -= q_b[e, a, l] * xe[j, l]
                row[2 + a] = x; row[2 + n_s + a] = -tau * (c * tc[a] - s * ts[a])


def _add_rows(p, q, wp, wq, out):
    for i in range(len(out)):
        out[i] += wp * p[i] + wq * q[i]


def _combine(linear, square, n_table, theta, n_a, n_s, a_max, q_cap, q_per, best_all, acc, gains, share):
    """Best gain of one period over its n_a phases, from the tables of the node; gains takes each, and share the
    part of the moon signal that the planet columns do not absorb."""
    f4 = np.float32
    turn = 1.0 / (2 * np.pi)
    best, floor = 0.0, 0.5 * best_all
    for j in range(n_a):
        acc[:] = f4(0.0)
        m00, m01, m11, whole = 0.0, 0.0, 0.0, 0.0
        for e in range(len(theta)):
            x = theta[e] * turn + j / n_a
            y = (x - np.floor(x)) * n_table
            i = min(int(y), n_table - 1)
            f = y - i
            _add_rows(linear[e, i], linear[e, i + 1], f4(1 - f), f4(f), acc)
            low, high = square[e, i], square[e, i + 1]
            p, r, q = (1 - f) * (1 - f), 2 * f * (1 - f), f * f
            m00 += p * low[0] + r * low[3] + q * high[0]
            m01 += p * low[1] + r * low[4] + q * high[1]
            m11 += p * low[2] + r * low[5] + q * high[2]
            whole += p * low[6] + r * low[7] + q * high[6]
        for a in range(n_s):
            x, y = float(acc[2 + a]), float(acc[2 + n_s + a])
            m00 -= x * x; m01 -= x * y; m11 -= y * y
        share[j] = m00 / whole if whole > 0 else 1.0
        gains[j] = _bounded_gain(m00, m11, m01, float(acc[0]), float(acc[1]), a_max, q_cap, q_per, floor)
        best = max(best, gains[j])
    return best


def _table_kernel(periods, taus, counts, theta, sense, seg_epoch, seg_start, seg_ns, seg_half, d8, expo, wm, full, ws,
                  wt, tr_lo, tr_hi, q_b, n_e, speed8, b28, u18, u28, i_norm8, a_max, q_max, q_per, shift_max, step,
                  min_phases, first, gains, out, work, share):
    """Best gain of every period from tables of the epoch contributions at a few periods (nodes).

    Within an epoch a small change of the period hardly moves the moon once the phase at the epoch is the same, while
    that phase changes fast from one period to the next because the epochs are far apart. The contributions are
    tabulated at the middle of stretches of periods whose moon tracks differ by at most step days, for phases step days
    apart, with the moon interpolated between phases. Stretches with fewer hypotheses than table rows are scored
    directly."""
    n_s = ws.shape[0]
    width = -(-(2 + 2 * n_s) // 8) * 8
    no_detail, no_choice = np.zeros((0, 0)), np.zeros(0, np.bool_)
    dn = np.zeros((max(1, np.max(seg_ns)), len(d8)), np.float32)
    span, half = 0.0, 0.0
    for g in range(len(seg_ns)):
        half = max(half, seg_half[g])
        for i in range(seg_start[g], seg_start[g + 1]):
            span = max(span, abs(d8[i]))
            for s in range(seg_ns[g]):
                dn[s, i] = d8[i] + expo[i] * ((s + 0.5) / seg_ns[g] - 0.5)
    reach = 1.0 / speed8
    acc = np.zeros(width, np.float32)
    best_all = 0.0
    n = len(periods)
    k = 0
    while k < n:
        omega = sense * 2 * np.pi / periods[k]
        end, hypotheses = k + 1, counts[k]
        while end < n:
            tau = max(taus[end], taus[k])
            move = abs(sense * 2 * np.pi / periods[end] - omega) * tau * min(span, tau + reach + half)
            if move + abs(taus[end] - taus[k]) > min(step, 2 * np.pi * taus[k] / min_phases):
                break
            hypotheses += counts[end]
            end += 1
        middle = (k + end - 1) // 2
        n_table = max(min_phases, int(np.ceil(2 * np.pi * taus[middle] / step)))
        if hypotheses < 1.5 * n_table:
            _rank_kernel(periods[k:end], taus[k:end], counts[k:end], theta[k:end], sense, seg_epoch, seg_start, seg_ns,
                         seg_half, d8, expo, wm, full, ws, wt, tr_lo, tr_hi, q_b, n_e, speed8, b28, u18, u28, i_norm8,
                         a_max, q_max, q_per, shift_max, first[k:end], no_choice, gains, out[k:end], no_detail, no_detail)
            work[0] += hypotheses
            for z in range(k, end):
                best_all = max(best_all, out[z])
            k = end
            continue
        linear = np.zeros((n_e, n_table + 1, width), np.float32)
        square = np.zeros((n_e, n_table + 1, 8))
        _fill_table(taus[middle], sense * 2 * np.pi / periods[middle], n_table, seg_epoch, seg_start, seg_ns, seg_half, d8,
                    expo, dn, wm, full, ws, wt, tr_lo, tr_hi, q_b, speed8, u18, u28, 1.0 - b28, i_norm8, linear, square)
        work[1] += n_table
        for z in range(k, end):
            q_cap = min(q_max, shift_max / taus[z]) if taus[z] > 0 else q_max
            out[z] = _combine(linear, square, n_table, theta[z], counts[z], n_s, a_max, q_cap, q_per, best_all, acc,
                              gains[first[z]:first[z] + counts[z]], share[first[z]:first[z] + counts[z]])
            best_all = max(best_all, out[z])
            work[2] += counts[z]
        k = end


if njit is not None:
    _curve_gain = njit(cache=True, fastmath=True, inline="always")(_curve_gain)
    _gain = njit(cache=True, fastmath=True, inline="always")(_gain)
    _bounded_gain = njit(cache=True, fastmath=True)(_bounded_gain)
    _cos_sin = njit(cache=True, fastmath=True, error_model="numpy")(_cos_sin)
    _shape, _dot, _dot3, _dot4, _turn, _turn2 = (njit(cache=True, fastmath=True, error_model="numpy", inline="always")(f)
                                          for f in (_shape, _dot, _dot3, _dot4, _turn, _turn2))
    _edge = njit(cache=True, fastmath=True, error_model="numpy")(_edge)
    _add_rows = njit(cache=True, fastmath=True, error_model="numpy", inline="always")(_add_rows)
    _combine = njit(cache=True, fastmath=True, error_model="numpy")(_combine)
    _fill_table = njit(cache=True, fastmath=True, error_model="numpy")(_fill_table)
    _rank_kernel = njit(cache=True, fastmath=True, error_model="numpy")(_rank_kernel)
    _table_kernel = njit(cache=True, fastmath=True, error_model="numpy")(_table_kernel)


def _root(matrix):
    """F with matrix = F F^T for a symmetric positive semi-definite matrix (or a stack of them). The matrix is scaled to
    a unit diagonal first: its columns have very different units, and the small ones would lose their digits."""
    scale = np.sqrt(np.clip(np.diagonal(matrix, axis1=-2, axis2=-1), 0.0, None))
    inverse = np.divide(1.0, scale, out=np.zeros_like(scale), where=scale > 0)
    scaled = 0.5 * (matrix + np.swapaxes(matrix, -1, -2)) * inverse[..., :, None] * inverse[..., None, :]
    values, vectors = np.linalg.eigh(scaled)
    return scale[..., :, None] * vectors * np.sqrt(np.clip(values, 0.0, None))[..., None, :]


def compress(epoch_of, dt, expo, nsub, w, r, shared, local, t0col, bin_width):
    """Sort the points by epoch, exposure samples and time, and gather those with one sample in bins of bin_width
    where that at least halves their number. Returns (epoch, nsub, time, exposure, sums), the sums being those of
    w, w r, w local, w shared, w t0, w t0^2, w t0 r, w t0 local, w t0 shared per element."""
    columns = np.column_stack([np.ones_like(r), r, local, shared, t0col, t0col * t0col, t0col * r, t0col[:, None] * local,
                               t0col[:, None] * shared]) * w[:, None]
    single = (nsub == 1) & (bin_width > 0)
    cell = np.floor(dt / (bin_width or 1.0)).astype(np.int64)
    key = epoch_of * (1 << 40) + cell + (1 << 39)
    keys, inverse = np.unique(key[single], return_inverse=True)
    if 2 * len(keys) < np.count_nonzero(single):
        weight = np.bincount(inverse, w[single])
        sums = np.column_stack([np.bincount(inverse, column) for column in columns[single].T])
        centre = np.bincount(inverse, w[single] * dt[single]) / weight
        epoch_of = np.r_[keys >> 40, epoch_of[~single]]
        dt, expo = np.r_[centre, dt[~single]], np.r_[np.zeros(len(keys)), expo[~single]]
        nsub = np.r_[np.ones(len(keys), np.int64), nsub[~single]]
        columns = np.vstack([sums, columns[~single]])
    order = np.lexsort((dt, nsub, epoch_of))
    return epoch_of[order], nsub[order], dt[order], expo[order], columns[order]


def rank_gains(periods, taus, counts, epochs, planet_t0, epoch_of, dt, expo, nsub, w, r, shared, local, t0col, speed,
               impact, u1, u2, i_norm, a_max, q_max, q_per, sense, s_inv, b_mat, d_inv, inv_right, shift_max=np.inf, step=TABLE_STEP,
               bins=BINS_PER_TRANSIT, work=None, detail=None, wanted=None,
               gains=None, phases=MIN_TABLE_PHASES, share=None):
    """Approximate best gain of every period over its counts[k] phases: from tables with step > 0, direct otherwise. With
    detail (3, periods) the scan is the exact one, in double precision (see `exact_scan`). gains, when given, takes the
    gain of every hypothesis (period by period), and wanted chooses the ones scored in a direct scan."""
    epoch_of, nsub = np.asarray(epoch_of, np.int64), np.asarray(nsub, np.int64)
    n_e, n_s, n_l = len(epochs), shared.shape[1], local.shape[1]
    # residual of the planet-only fit, and the columns whitened: local F_e with D_e^-1 = F_e F_e^T, shared G with
    # S^-1 = G G^T; then the projection of a hypothesis is a sum of squares
    r = r - shared @ inv_right[:n_s] - np.sum(local * inv_right[n_s:].reshape(n_e, n_l)[epoch_of], axis=1)
    f = _root(d_inv.reshape(n_e, n_l, n_l))
    s_inv = np.asarray(s_inv, float)
    kept = np.flatnonzero(np.any(shared != 0, axis=0))
    if detail is None:
        g = _root(s_inv)
        g = g[:, np.max(np.abs(g), axis=0) > 0]
    else:
        g = np.eye(n_s)[:, kept]
    local = np.einsum("il,ilm->im", local, f[epoch_of])
    shared = shared @ g
    n_g = shared.shape[1]
    q_b = np.zeros((n_e, n_g, n_l))
    for a in range(n_g):
        for l in range(n_l):
            q_b[:, a, l] = np.bincount(epoch_of, w * shared[:, a] * local[:, l], minlength=n_e)
    ep, ns, d, ex, c = compress(epoch_of, dt, expo, nsub, w, r, shared, local, t0col, 2.0 / speed / bins if bins else 0.0)
    change = np.flatnonzero(np.r_[True, (np.diff(ep) != 0) | (np.diff(ns) != 0)])
    start = np.r_[change, len(d)]
    c = np.ascontiguousarray(c.T, np.float32 if detail is None else np.float64)
    i_l, i_s, i_t = 2, 2 + n_l, 2 + n_l + n_g
    inside = np.any(c[i_s:i_t + 1] != 0, axis=0)
    lo, hi = np.zeros(len(change), np.int64), np.zeros(len(change), np.int64)
    for q, (a, b) in enumerate(zip(start[:-1], start[1:])):
        hit = np.flatnonzero(inside[a:b])
        lo[q], hi[q] = (a + hit[0], a + hit[-1] + 1) if len(hit) else (a, a)
    half = np.array([0.5 * np.max(ex[a:b]) for a, b in zip(start[:-1], start[1:])])
    periods = np.asarray(periods, float)
    theta = sense * (((np.asarray(epochs, float)[None, :] - planet_t0) % periods[:, None]) / periods[:, None] * 2 * np.pi)
    out = np.zeros(len(periods))
    work = np.zeros(3, np.int64) if work is None else work
    kernel = (periods, np.asarray(taus, float), np.asarray(counts, np.int64), theta, float(sense), ep[change], start,
                 ns[change], half, d, ex, c[0], c[1:i_s], c[i_s:i_t], c[i_t:], lo, hi, q_b,
                 n_e, float(speed), float(impact) ** 2, float(u1), float(u2), float(i_norm), float(a_max), float(q_max),
                 float(q_per), float(shift_max))
    counts = np.asarray(counts, np.int64)
    first = np.r_[0, np.cumsum(counts)][:-1]
    if step:
        _table_kernel(*kernel, step * 2.0 / speed, phases, first, np.empty(int(np.sum(counts))) if gains is None else gains, out,
                      work, np.full(int(np.sum(counts)), np.inf) if share is None else share)
    else:
        _rank_kernel(*kernel, first, np.zeros(0, bool) if wanted is None else wanted,
                     np.zeros(0) if gains is None else gains, out, np.zeros((0, 0)) if detail is None else detail,
                     np.ascontiguousarray(s_inv[np.ix_(kept, kept)], float))
    return out


def exact_scan(periods, taus, counts, **scan):
    """(gain, phase index, (R_m/R_*)^2, q) of the best phase of every period, in double precision and without binning:
    the results of `moving._scan_kernel` to rounding, several times faster."""
    detail = np.zeros((3, len(periods)))
    gain = rank_gains(periods, taus, counts, step=0, bins=0, detail=detail, **scan)
    return gain, detail[0].astype(np.int64), detail[1], detail[2]


TABLE_MARGIN = 0.2      # least margin below the best gain of what is scored again after the tables, relative
DIRECT_MARGIN = 0.01    # the same after the direct single-precision scores
TABLE_SAFETY = 2.0      # the margins are at least this many times the ERROR_PERCENTILE of the errors of what is scored again
DIRECT_SAFETY = 10.0
HIDDEN_MARGIN = 0.4     # error of the square root of a table gain, times the root of the part of the moon the planet leaves
ERROR_PERCENTILE = 99.9
TABLE_LEAST = 3000      # hypotheses scored again after the tables at least, so that their errors are well measured


def _refine(rough, score, relative, safety, floor, least=0):
    """Score again the hypotheses whose rough gain is within a margin of the best, and at least the `least` best. The
    margin grows until it is safety times the ERROR_PERCENTILE of the differences between both scores (a rare hypothesis
    with a point of the curve right at the limb of the moon has a larger one). Returns the new gains, -inf for the ones
    left out."""
    fine = np.full(len(rough), -np.inf)
    best = np.max(rough)
    margin = max(relative * best, floor)
    if least and least < len(rough):
        margin = max(margin, best - np.partition(rough, len(rough) - least)[len(rough) - least])
    while True:
        new = np.flatnonzero((rough >= best - margin) & np.isneginf(fine))
        if len(new):
            fine[new] = score(new)
        done = np.isfinite(fine)
        best = np.max(fine[done])
        half = 0.5 * best   # gains below half the best may be upper bounds (see _bounded_gain), not to be compared
        errors = np.abs(np.maximum(fine[done], half) - np.maximum(rough[done], half))
        rank = min(len(errors) - 1, int(np.ceil(ERROR_PERCENTILE / 100 * len(errors))))
        needed = max(relative * best, floor, safety * np.partition(errors, rank)[rank])
        if needed <= margin and not np.any((rough >= best - margin) & ~done):
            return fine
        margin = max(margin, needed)


def best_gain(periods, taus, counts, **scan):
    """Best gain of the grid, the index of its period and the hypotheses scored (directly, exactly).

    The tables select the hypotheses (period, phase) scored directly in single precision, and those select the ones that
    the exact scan scores, whose gain is returned."""
    counts = np.asarray(counts, np.int64)
    first = np.r_[0, np.cumsum(counts)]
    period_of = np.repeat(np.arange(len(counts)), counts)

    def score(index, **how):
        rows, position = np.unique(period_of[index], return_inverse=True)
        local = np.r_[0, np.cumsum(counts[rows])]
        slot = local[position] + index - first[rows][position]
        wanted, gains = np.zeros(local[-1], bool), np.zeros(local[-1])
        wanted[slot] = True
        rank_gains(periods[rows], taus[rows], counts[rows], step=0, bins=0, wanted=wanted, gains=gains, **how, **scan)
        return gains[slot]

    rough, share = np.empty(first[-1]), np.full(first[-1], np.inf)
    rank_gains(periods, taus, counts, gains=rough, share=share, **scan)
    fine = _refine(rough, score, TABLE_MARGIN, TABLE_SAFETY, 0.5, TABLE_LEAST)
    # A moon hidden by the planet at every transit (its period fits a whole number of times in the planet's) leaves a
    # small part of its signal, and the error of the tables grows as that part shrinks.
    reachable = np.sqrt(np.maximum(rough, 0.0)) + HIDDEN_MARGIN / np.sqrt(np.maximum(share, 1e-6))
    hidden = np.flatnonzero((reachable >= np.sqrt(max(np.max(fine), 0.0))) & np.isneginf(fine))
    if len(hidden):
        fine[hidden] = score(hidden)
    final = _refine(fine, lambda index: score(index, detail=np.zeros((3, len(np.unique(period_of[index]))))),
                    DIRECT_MARGIN, DIRECT_SAFETY, 0.05)
    k = int(np.argmax(final))
    return float(final[k]), int(period_of[k]), (int(np.isfinite(fine).sum()), int(np.isfinite(final).sum()))
