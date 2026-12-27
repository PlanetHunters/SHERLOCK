"""Time-windowed biweight trend, the same estimator as wotan.flatten(method='biweight') (Hippke et al. 2019, AJ 158,
143), several times faster on one core: the windows are kept sorted while they slide, so the median and the median
absolute deviation cost a binary search instead of a selection, the points of the trend that the caller does not use
(the masked ones) are not computed, and the iterations reuse one buffer. The trends agree with wotan to rounding."""
import numpy as np

try:
    from numba import njit
except ImportError:
    njit = None

CVAL = 5.0          # wotan's default tuning constant of the biweight, in median absolute deviations
TOLERANCE = 1e-6    # wotan's constants.FTOL


def _kth_deviation(ordered, n, centre, split, k):
    """k-th smallest (from 0) of |ordered - centre|, ordered[:split] <= centre <= ordered[split:]."""
    below, above = split, n - split
    low, high = max(0, k + 1 - above), min(k + 1, below)     # how many of the k + 1 smallest lie below the centre
    while low < high:
        i = (low + high) // 2
        # deviations below grow leftwards from split - 1, above rightwards from split
        if centre - ordered[split - 1 - i] < ordered[split + k - i] - centre:
            low = i + 1
        else:
            high = i
    value = 0.0
    if low > 0:
        value = abs(ordered[split - low] - centre)
    if k + 1 - low > 0:
        value = max(value, abs(ordered[split + k - low] - centre))
    return value


def _step(data, centre, inverse):
    top, bottom = 0.0, 0.0
    for i in range(len(data)):
        distance = data[i] - centre
        x = distance * inverse
        x = 1.0 - x * x
        weight = x * x if x > 0.0 else 0.0
        top += distance * weight
        bottom += weight
    return top / bottom


def _segment_trend(time, flux, used, half_window, trend):
    """Trend of one segment without gaps at its used points (nan elsewhere)."""
    size = len(time)
    data = np.empty(size)
    count = np.zeros(size + 1, np.int64)     # points kept before each index
    for i in range(size):
        # wotan drops the masked points and any negative flux
        keep = used[i] and flux[i] > -0.000000000001
        if keep:
            data[count[i]] = flux[i]
        count[i + 1] = count[i] + (1 if keep else 0)
    ordered = np.empty(size)
    n, first, last, start, end = 0, 0, 0, 0, 0
    for i in range(size):
        while time[start] < time[i] - half_window:
            start += 1
        while time[end] < time[i] + half_window and end < size - 1:
            end += 1
        if not used[i]:
            trend[i] = np.nan
            continue
        new_first, new_last = count[start], count[end]
        if new_first >= last or n == 0:
            n = new_last - new_first
            if n > 0:
                ordered[:n] = np.sort(data[new_first:new_last])
        else:
            for z in range(first, new_first):
                p = np.searchsorted(ordered[:n], data[z])
                for y in range(p, n - 1):
                    ordered[y] = ordered[y + 1]
                n -= 1
            for z in range(last, new_last):
                p = np.searchsorted(ordered[:n], data[z])
                for y in range(n, p, -1):
                    ordered[y] = ordered[y - 1]
                ordered[p] = data[z]
                n += 1
        first, last = new_first, new_last
        if n <= 0:
            n = 0
            trend[i] = np.nan
            continue
        middle = n // 2
        centre = ordered[middle] if n % 2 else (ordered[middle - 1] + ordered[middle]) / 2
        split = np.searchsorted(ordered[:n], centre)
        mad = _kth_deviation(ordered, n, centre, split, middle)
        if n % 2 == 0:
            mad = (mad + _kth_deviation(ordered, n, centre, split, middle - 1)) / 2
        if mad == 0:
            trend[i] = centre
            continue
        inverse = 1 / (CVAL * mad)
        window = data[first:last]
        for _ in range(1000):
            before = centre
            centre += _step(window, centre, inverse)
            if not abs(before - centre) > TOLERANCE:
                break
        trend[i] = centre


if njit is not None:
    _kth_deviation = njit(cache=True)(_kth_deviation)
    _step = njit(cache=True, fastmath=True, error_model="numpy")(_step)
    _segment_trend = njit(cache=True)(_segment_trend)


def biweight_trend(time, flux, window_length, mask=None):
    """Biweight trend of a sorted light curve, nan where masked. Same segments as wotan: split at gaps longer than half
    the window."""
    time, flux = np.asarray(time, float), np.asarray(flux, float)
    if njit is None:
        import wotan
        return wotan.flatten(time, flux, method='biweight', window_length=window_length, return_trend=True, mask=mask)[1]
    trend = np.full(len(time), np.nan)
    valid = np.flatnonzero(~np.isnan(time * flux))
    t, f = time[valid], flux[valid]
    used = np.ones(len(t), bool) if mask is None else ~np.asarray(mask, bool)[valid]
    out = np.full(len(t), np.nan)
    cuts = np.r_[0, np.flatnonzero(np.diff(t) > window_length / 2) + 1, len(t)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b > a:
            _segment_trend(t[a:b], f[a:b], used[a:b], window_length / 2, out[a:b])
    out[out == 0] = np.nan
    trend[valid] = out
    return trend
