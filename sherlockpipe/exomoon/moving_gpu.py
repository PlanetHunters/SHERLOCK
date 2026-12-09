"""Optional GPU version of the moving-moon scan kernel (`moving._scan_kernel`), with numba-cuda.

The moving search scores every (period, phase) hypothesis against the same light curve, which is a natural fit for a
GPU: one thread per hypothesis. This module computes the same quantities as the compiled CPU kernel (shared planet columns plus one
depth column per epoch, the block projection of `MovingMoonSearch.moving_schur`) and returns the same arrays: per period, the gain, phase index
and amplitudes of its best phase. Results agree with the CPU kernel up to rounding (double precision throughout).

Two kernels:
- one thread per period: the wobble moments of the planet-transit points (the wobble is linear in the cosine and sine
  of the moon phase, so its sums for every phase follow from them), shared part and per epoch;
- one thread per (period, phase): the moon-dip sums, epoch by epoch, folded into the block projection at the end of
  each epoch (so no per-epoch arrays per thread), then the bounded two-amplitude fit (`moving._bounded_best`).

Needs numba-cuda and a CUDA GPU; `available()` says whether it can run. Install: pip install "numba-cuda[cu13]" (or
[cu12]) next to numba; when the CUDA libraries are installed in a folder that is not a site directory, add that
folder to PYTHONPATH (the numba.cuda redirector is imported here) and its nvidia/cu13/lib to LD_LIBRARY_PATH.
"""
import logging
import math

import numpy as np

try:  # numba-cuda replaces the numba.cuda bundled with numba through this redirector (normally a .pth file)
    import _numba_cuda_redirector  # noqa: F401
except ImportError:
    pass

MAX_SHARED = 8   # most shared planet columns the GPU kernel handles (the search uses 6)
THREADS = 128

_STATE = {"checked": False, "ok": False, "reason": None, "kernels": None}


def available():
    """True when numba-cuda can run kernels on a GPU here (checked once per process)."""
    if not _STATE["checked"]:
        _STATE["checked"] = True
        try:
            from numba import cuda
            if not cuda.is_available():
                _STATE["reason"] = "numba-cuda finds no usable GPU"
            else:
                _STATE["kernels"] = _build_kernels()
                _STATE["ok"] = True
        except Exception as error:  # no numba-cuda, no driver, no libraries
            _STATE["reason"] = f"{type(error).__name__}: {error}"
        if not _STATE["ok"]:
            logging.info("Moving search on the GPU unavailable (%s); the CPU kernel is used", _STATE["reason"])
    return _STATE["ok"]


def disable(reason):
    """Stop using the GPU in this process (after an error), so later scans run on the CPU."""
    _STATE["checked"], _STATE["ok"], _STATE["reason"] = True, False, reason


def unavailable_reason():
    available()
    return _STATE["reason"]


def _build_kernels():
    from numba import cuda
    from sherlockpipe.exomoon.moving import MAX_SUBSAMPLES, _CURVE_SAMPLES, _GOLDEN_STEPS

    @cuda.jit(device=True)
    def gain2(a, q, m00, m11, m01, v0, v1):
        return 2 * (a * v0 + q * v1) - (a * a * m00 + 2 * a * q * m01 + q * q * m11)

    @cuda.jit(device=True)
    def bounded_best(m00, m11, m01, v0, v1, a_max, q_max, q_per):
        """Device version of `moving._bounded_best` (the same steps)."""
        best_g, best_a, best_q = 0.0, 0.0, 0.0
        if not (a_max > 0):
            return best_g, best_a, best_q
        det = m00 * m11 - m01 * m01
        if det > 0:
            a = (v0 * m11 - v1 * m01) / det
            q = (v1 * m00 - v0 * m01) / det
            if 0.0 <= a <= a_max and q >= 0.0 and q <= min(q_max, q_per * a ** 1.5):
                g = gain2(a, q, m00, m11, m01, v0, v1)
                if g > best_g:
                    best_g, best_a, best_q = g, a, q
        if m00 > 0:
            a = min(max(v0 / m00, 0.0), a_max)
        else:
            a = a_max if v0 > 0 else 0.0
        g = gain2(a, 0.0, m00, m11, m01, v0, v1)
        if g > best_g:
            best_g, best_a, best_q = g, a, 0.0
        cap = min(q_max, q_per * a_max ** 1.5)
        if cap > 0:
            slope = v1 - m01 * a_max
            if m11 > 0:
                q = min(max(slope / m11, 0.0), cap)
            else:
                q = cap if slope > 0 else 0.0
            g = gain2(a_max, q, m00, m11, m01, v0, v1)
            if g > best_g:
                best_g, best_a, best_q = g, a_max, q
        if not (q_per > 0 and q_max > 0):
            return best_g, best_a, best_q
        a_c = (q_max / q_per) ** (2.0 / 3.0)
        if a_c < a_max:
            if m00 > 0:
                a = min(max((v0 - m01 * q_max) / m00, a_c), a_max)
            else:
                a = a_max if v0 - m01 * q_max > 0 else a_c
            g = gain2(a, q_max, m00, m11, m01, v0, v1)
            if g > best_g:
                best_g, best_a, best_q = g, a, q_max
        a_hi = min(a_c, a_max)
        k_best = 0
        h_best = -1e300
        for k in range(_CURVE_SAMPLES + 1):
            a = a_hi * k / _CURVE_SAMPLES
            h = gain2(a, q_per * a ** 1.5, m00, m11, m01, v0, v1)
            if h > h_best:
                k_best = k
                h_best = h
        lo = a_hi * max(k_best - 1, 0) / _CURVE_SAMPLES
        hi = a_hi * min(k_best + 1, _CURVE_SAMPLES) / _CURVE_SAMPLES
        ratio = 0.6180339887498949
        x1 = hi - ratio * (hi - lo)
        x2 = lo + ratio * (hi - lo)
        h1 = gain2(x1, q_per * x1 ** 1.5, m00, m11, m01, v0, v1)
        h2 = gain2(x2, q_per * x2 ** 1.5, m00, m11, m01, v0, v1)
        for _ in range(_GOLDEN_STEPS):
            if h1 < h2:
                lo = x1
                x1 = x2
                h1 = h2
                x2 = lo + ratio * (hi - lo)
                h2 = gain2(x2, q_per * x2 ** 1.5, m00, m11, m01, v0, v1)
            else:
                hi = x2
                x2 = x1
                h2 = h1
                x1 = hi - ratio * (hi - lo)
                h1 = gain2(x1, q_per * x1 ** 1.5, m00, m11, m01, v0, v1)
        if h1 > best_g:
            best_g, best_a, best_q = h1, x1, q_per * x1 ** 1.5
        if h2 > best_g:
            best_g, best_a, best_q = h2, x2, q_per * x2 ** 1.5
        a = a_hi * k_best / _CURVE_SAMPLES
        if h_best > best_g:
            best_g, best_a, best_q = h_best, a, q_per * a ** 1.5
        return best_g, best_a, best_q

    @cuda.jit(device=True)
    def coupled_best(m00, m11, m01, v0, v1, a_max, q_max, q_per):
        """Device version of the legacy `moving._coupled_best` (stepwise rebuild)."""
        best_gain = 0.0
        best_a = 0.0
        best_q = 0.0
        det = m00 * m11 - m01 * m01
        for case in range(3):
            if case == 0:
                if det > 0:
                    a = (v0 * m11 - v1 * m01) / det
                    q = (v1 * m00 - v0 * m01) / det
                else:
                    a = 0.0
                    q = 0.0
            elif case == 1:
                a = v0 / m00 if m00 > 0 else 0.0
                q = 0.0
            else:
                a = v0 / m00 if m00 > 0 else 0.0
                a = min(max(a, 0.0), a_max)
                q = 1e300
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
                best_gain = g
                best_a = a
                best_q = q
        return best_gain, best_a, best_q

    @cuda.jit
    def wobble_moments(periods, epochs, planet_t0, epoch_of, dt, w, r, shared, local, t0col, tr_idx, sense, wob_rel,
                       scalars, wcd_s, wsd_s, wcd_e, wsd_e):
        k = cuda.grid(1)
        if k >= periods.shape[0]:
            return
        period = periods[k]
        omega = 2 * math.pi / period
        n_s = shared.shape[1]
        wcc = 0.0
        wss = 0.0
        wcs = 0.0
        wcr = 0.0
        wsr = 0.0
        for a in range(n_s):
            wcd_s[k, a] = 0.0
            wsd_s[k, a] = 0.0
        for e in range(epochs.shape[0]):
            wcd_e[k, e] = 0.0
            wsd_e[k, e] = 0.0
        for idx in range(tr_idx.shape[0]):
            i = tr_idx[idx]
            e = epoch_of[i]
            theta_e = sense * (((epochs[e] - planet_t0) % period) / period * 2 * math.pi)
            theta = theta_e + sense * omega * dt[i]
            c0 = math.cos(theta) - wob_rel * math.cos(theta_e)
            s0 = math.sin(theta) - wob_rel * math.sin(theta_e)
            ti = t0col[i]
            a2 = w[i] * ti * ti
            wcc += a2 * c0 * c0
            wss += a2 * s0 * s0
            wcs += a2 * c0 * s0
            bc = w[i] * ti * c0
            bs = w[i] * ti * s0
            wcr += bc * r[i]
            wsr += bs * r[i]
            for a in range(n_s):
                wcd_s[k, a] += bc * shared[i, a]
                wsd_s[k, a] += bs * shared[i, a]
            wcd_e[k, e] += bc * local[i]
            wsd_e[k, e] += bs * local[i]
        scalars[k, 0] = wcc
        scalars[k, 1] = wss
        scalars[k, 2] = wcs
        scalars[k, 3] = wcr
        scalars[k, 4] = wsr

    @cuda.jit
    def scan(periods, taus, cos_alpha, sin_alpha, epochs, planet_t0, order, ep_start, dt, expo, nsub, w, r, shared,
             local, t0col, s_inv, b_mat, d_inv, inv_right, speed, b2, u1, u2, i_norm, a_max, q_max, q_per, sense,
             wob_rel, exact, scalars, wcd_s, wsd_s, wcd_e, wsd_e, out_gain, out_a, out_q):
        h = cuda.grid(1)
        n_a = cos_alpha.shape[0]
        n_p = periods.shape[0]
        if h >= n_p * n_a:
            return
        k = h // n_a
        j = h - k * n_a
        period = periods[k]
        tau = taus[k]
        omega = 2 * math.pi / period
        ca = cos_alpha[j]
        sa = sin_alpha[j]
        reach = 1.0 / speed if speed > 0 else 1e300
        n_s = shared.shape[1]
        sms = cuda.local.array(MAX_SHARED, np.float64)
        tm = cuda.local.array(MAX_SHARED, np.float64)
        tw = cuda.local.array(MAX_SHARED, np.float64)
        for a in range(n_s):
            sms[a] = 0.0
            tm[a] = 0.0
            tw[a] = 0.0
        smm = 0.0
        smr = 0.0
        smw = 0.0
        q_mm = 0.0
        q_ww = 0.0
        q_mw = 0.0
        v0_loc = 0.0
        v1_loc = 0.0
        for e in range(epochs.shape[0]):
            theta_e = sense * (((epochs[e] - planet_t0) % period) / period * 2 * math.pi)
            c_e = math.cos(theta_e) * ca - math.sin(theta_e) * sa
            xe = 0.0
            for pos in range(ep_start[e], ep_start[e + 1]):
                i = order[pos]
                di = dt[i]
                if abs(di) - tau - 0.5 * expo[i] >= reach:
                    continue
                ns = nsub[i]
                m = 0.0
                for s in range(ns):
                    d = di + expo[i] * ((s + 0.5) / ns - 0.5) if ns > 1 else di
                    theta = theta_e + sense * omega * d
                    c = math.cos(theta) * ca - math.sin(theta) * sa
                    x = speed * (d - tau * c)
                    r2 = x * x + b2
                    if r2 < 1.0:
                        mu = math.sqrt(1.0 - r2)
                        m -= (1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2) / i_norm
                if m == 0.0:
                    continue
                m /= ns
                theta = theta_e + sense * omega * di
                c_wob = math.cos(theta) * ca - math.sin(theta) * sa - wob_rel * c_e
                wm = w[i] * m
                smm += wm * m
                smr += wm * r[i]
                smw -= wm * t0col[i] * tau * c_wob
                for a in range(n_s):
                    sms[a] += wm * shared[i, a]
                xe += wm * local[i]
            xw = -tau * (ca * wcd_e[k, e] - sa * wsd_e[k, e])
            de = d_inv[e]
            for a in range(n_s):
                tm[a] -= b_mat[a, e] * de * xe
                tw[a] -= b_mat[a, e] * de * xw
            q_mm += xe * de * xe
            q_ww += xw * de * xw
            q_mw += xe * de * xw
            v0_loc += xe * inv_right[n_s + e]
            v1_loc += xw * inv_right[n_s + e]
        sww = tau * tau * (ca * ca * scalars[k, 0] + sa * sa * scalars[k, 1] - 2 * ca * sa * scalars[k, 2])
        swr = -tau * (ca * scalars[k, 3] - sa * scalars[k, 4])
        v0 = smr - v0_loc
        v1 = swr - v1_loc
        for a in range(n_s):
            sw_a = -tau * (ca * wcd_s[k, a] - sa * wsd_s[k, a])
            v0 -= sms[a] * inv_right[a]
            v1 -= sw_a * inv_right[a]
            tm[a] += sms[a]
            tw[a] += sw_a
        m00 = smm - q_mm
        m11 = sww - q_ww
        m01 = smw - q_mw
        for a1 in range(n_s):
            sm = 0.0
            sw = 0.0
            for a2 in range(n_s):
                sm += s_inv[a1, a2] * tm[a2]
                sw += s_inv[a1, a2] * tw[a2]
            m00 -= tm[a1] * sm
            m11 -= tw[a1] * sw
            m01 -= tm[a1] * sw
        if exact:
            g, amp_a, amp_q = bounded_best(m00, m11, m01, v0, v1, a_max, q_max, q_per)
        else:
            g, amp_a, amp_q = coupled_best(m00, m11, m01, v0, v1, a_max, q_max, q_per)
        out_gain[k, j] = g
        out_a[k, j] = amp_a
        out_q[k, j] = amp_q

    return wobble_moments, scan


def scan_kernel_gpu(periods, taus, cos_alpha, sin_alpha, epochs, planet_t0, epoch_of, dt, expo, nsub, w, r, shared,
                    local, t0col, speed, impact, u1, u2, i_norm, a_max, q_max, q_per, sense, s_inv, b_mat, d_inv,
                    inv_right, wob_rel=1.0, exact=1):
    """GPU version of `moving._scan_kernel` (one per-epoch column, the block projection): (gain, alpha index, a, q)
    per period, the best phase of each (the first of equal gains, as on the CPU)."""
    from numba import cuda
    wobble_moments, scan = _STATE["kernels"]
    n_p, n_a, n_e, n_s = len(periods), len(cos_alpha), len(epochs), shared.shape[1]
    if n_s > MAX_SHARED or local.shape[1] != 1:
        raise ValueError("GPU moving kernel: unsupported planet design")
    epoch_of = np.asarray(epoch_of, np.int64)
    order = np.lexsort((np.asarray(dt, float), epoch_of)).astype(np.int64)
    ep_start = np.searchsorted(epoch_of[order], np.arange(n_e + 1)).astype(np.int64)
    tr_idx = np.flatnonzero(np.asarray(t0col) != 0.0).astype(np.int64)
    if len(tr_idx) == 0:
        tr_idx = np.zeros(0, np.int64)
    to = cuda.to_device
    d = dict(periods=to(np.ascontiguousarray(periods, float)), taus=to(np.ascontiguousarray(taus, float)),
             ca=to(np.ascontiguousarray(cos_alpha, float)), sa=to(np.ascontiguousarray(sin_alpha, float)),
             epochs=to(np.ascontiguousarray(epochs, float)), epoch_of=to(epoch_of), order=to(order),
             ep_start=to(ep_start), tr_idx=to(tr_idx), dt=to(np.ascontiguousarray(dt, float)),
             expo=to(np.ascontiguousarray(expo, float)), nsub=to(np.ascontiguousarray(nsub, np.int64)),
             w=to(np.ascontiguousarray(w, float)), r=to(np.ascontiguousarray(r, float)),
             shared=to(np.ascontiguousarray(shared, float)), local=to(np.ascontiguousarray(local[:, 0], float)),
             t0col=to(np.ascontiguousarray(t0col, float)), s_inv=to(np.ascontiguousarray(s_inv, float)),
             b_mat=to(np.ascontiguousarray(b_mat, float)), d_inv=to(np.ascontiguousarray(d_inv, float)),
             inv_right=to(np.ascontiguousarray(inv_right, float)))
    scalars = cuda.device_array((n_p, 5))
    wcd_s, wsd_s = cuda.device_array((n_p, n_s)), cuda.device_array((n_p, n_s))
    wcd_e, wsd_e = cuda.device_array((n_p, max(n_e, 1))), cuda.device_array((n_p, max(n_e, 1)))
    wobble_moments[(n_p + THREADS - 1) // THREADS, THREADS](
        d["periods"], d["epochs"], float(planet_t0), d["epoch_of"], d["dt"], d["w"], d["r"], d["shared"], d["local"],
        d["t0col"], d["tr_idx"], float(sense), float(wob_rel), scalars, wcd_s, wsd_s, wcd_e, wsd_e)
    out_gain, out_a, out_q = (cuda.device_array((n_p, n_a)) for _ in range(3))
    total = n_p * n_a
    scan[(total + THREADS - 1) // THREADS, THREADS](
        d["periods"], d["taus"], d["ca"], d["sa"], d["epochs"], float(planet_t0), d["order"], d["ep_start"], d["dt"],
        d["expo"], d["nsub"], d["w"], d["r"], d["shared"], d["local"], d["t0col"], d["s_inv"], d["b_mat"],
        d["d_inv"], d["inv_right"], float(speed), float(impact) ** 2, float(u1), float(u2), float(i_norm),
        float(a_max), float(q_max), float(q_per), float(sense), float(wob_rel), int(exact), scalars, wcd_s, wsd_s,
        wcd_e, wsd_e, out_gain,
        out_a, out_q)
    gains, amps_a, amps_q = out_gain.copy_to_host(), out_a.copy_to_host(), out_q.copy_to_host()
    best = np.argmax(gains, axis=1)
    rows = np.arange(n_p)
    return gains[rows, best], best.astype(np.int64), amps_a[rows, best], amps_q[rows, best]
