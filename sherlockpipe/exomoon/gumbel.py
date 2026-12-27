"""Gumbel fit of the null SNRs, compiled: the maximum likelihood of scipy.stats.gumbel_r.fit (the scale is the root of
mean(x) - weighted mean(x, exp(-x / scale)) - scale, the location follows), solved to rounding. The bootstrap of the
false-alarm probability repeats it 1000 times, which with scipy took longer than many null searches."""
import numpy as np
from scipy import stats

try:
    from numba import njit
except ImportError:
    njit = None


def _fit(data):
    """(location, scale) of the Gumbel maximum likelihood, scale nan when the iterations do not converge."""
    n = len(data)
    mean, low = 0.0, data[0]
    for i in range(n):
        mean += data[i]
        low = min(low, data[i])
    mean /= n
    spread = mean - low
    if not spread > 0:
        return np.nan, np.nan
    # the root lies in (0, spread]: the weighted mean is between the smallest value and the mean
    left, right, scale = 0.0, spread, 0.78 * np.sqrt(np.mean((data - mean) ** 2))
    if not 0 < scale < spread:
        scale = 0.5 * spread
    for _ in range(200):
        s0, s1, s2 = 0.0, 0.0, 0.0
        for i in range(n):
            x = data[i] - low
            weight = np.exp(-x / scale)
            s0 += weight; s1 += weight * x; s2 += weight * x * x
        average = s1 / s0
        value = spread - average - scale     # decreases with the scale
        if value > 0:
            left = scale
        else:
            right = scale
        slope = -(s2 / s0 - average * average) / (scale * scale) - 1.0
        new = scale - value / slope
        if not left < new < right:
            new = 0.5 * (left + right)
        done = abs(new - scale) <= 4e-16 * scale
        scale = new
        if done or right - left <= 4e-16 * right:
            break
    else:
        # the last digits can alternate: accept a change at rounding level
        if abs(value) > 1e-13 * spread:
            return np.nan, np.nan
    s0 = 0.0
    for i in range(n):
        s0 += np.exp(-(data[i] - low) / scale)
    return low - scale * np.log(s0 / n), scale


if njit is not None:
    _fit = njit(cache=True)(_fit)


def gumbel_fit(data):
    """scipy.stats.gumbel_r.fit(data), to rounding."""
    data = np.asarray(data, float)
    if njit is not None and len(data) > 1 and np.all(np.isfinite(data)):
        loc, scale = _fit(data)
        if np.isfinite(scale) and scale > 0:
            return float(loc), float(scale)
    return stats.gumbel_r.fit(data)


def gumbel_sf(value, loc, scale):
    """scipy.stats.gumbel_r.sf(value, loc, scale) of one value."""
    return float(-np.expm1(-np.exp(-(value - loc) / scale)))
