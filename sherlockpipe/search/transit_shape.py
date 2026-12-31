"""Duration of a detected transit, measured on the folded light curve."""
import numpy as np

# Duration and centre are searched relative to the duration of the search, which is only a first guess
DURATION_FACTORS = np.geomspace(0.3, 1.5, 60)
CENTRE_SHIFTS = np.linspace(-0.25, 0.25, 21)
# Length of the ingress as a fraction of the total duration: from nearly a box to a V, the shape of a grazing transit
INGRESS_FRACTIONS = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
WINDOW_DURATIONS = 2.0   # half width of the data used, in durations of the search
MIN_POINTS = 10


def measure_duration(time, flux, period, t0, duration):
    """Total duration (first to last contact, days) of the trapezoid that fits best the light curve folded at ``period``
    around ``t0``, with its centre, ingress length, depth and baseline free. ``duration`` (days) is the first guess; it
    is returned when the data do not allow a measurement (too few points or no dip)."""
    time, flux = np.asarray(time, float), np.asarray(flux, float)
    finite = np.isfinite(time) & np.isfinite(flux)
    phase = (time[finite] - t0 + period / 2) % period - period / 2
    near = np.abs(phase) < min(WINDOW_DURATIONS * duration, period / 2)
    x, y = phase[near], flux[finite][near]
    if len(x) < MIN_POINTS:
        return duration
    y = y - np.mean(y)
    best_gain, best_duration = 0.0, duration
    for shift in CENTRE_SHIFTS * duration:
        distance = np.abs(x - shift)
        for total in DURATION_FACTORS * duration:
            ramp = (total / 2 - distance) / total
            # one row per ingress length: 0 outside the transit, 1 on its flat bottom
            shapes = np.clip(ramp[None, :] / INGRESS_FRACTIONS[:, None], 0, 1)
            shapes -= shapes.mean(axis=1, keepdims=True)
            projection = shapes @ y
            norm = np.einsum('ij,ij->i', shapes, shapes)
            # chi square gained by a dip of this shape (a bump gains nothing)
            gain = np.where((norm > 0) & (projection < 0), projection ** 2 / np.where(norm > 0, norm, 1), 0)
            if gain.max() > best_gain:
                best_gain, best_duration = gain.max(), total
    return best_duration


def remeasure_transits(results, time, flux):
    """Measures the duration of the transit that TLS found and writes into ``results`` the duration and every value
    that depends on which points are in transit, with the definitions of TLS: the depth (mean flux) of each transit and
    of the odd and even ones, their mismatch, the number of transits with data and the S/N. TLS 2 takes the duration
    from a fixed transit shape on its trial periods, which is too long for grazing transits and on coarse grids, and
    dilutes the depth. The period, T0, SDE, rp_rs and the model light curves stay those of TLS."""
    if not (np.isfinite(results.period) and np.isfinite(results.T0) and results.T0 != 0):
        return results
    time, flux = np.asarray(time, float), np.asarray(flux, float)
    finite = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[finite], flux[finite]
    duration = measure_duration(time, flux, results.period, results.T0, results.duration)
    mids = np.asarray(results.transit_times, float)
    inside = [flux[np.abs(time - mid) <= duration / 2] for mid in mids]
    depths = np.array([np.mean(points) if len(points) else np.nan for points in inside])
    errors = np.array([np.std(points) / np.sqrt(len(points)) if len(points) else np.nan for points in inside])
    parity = {}
    for name, points in (("even", inside[0::2]), ("odd", inside[1::2])):
        points = np.concatenate(points) if points else np.array([])
        parity[name] = (np.mean(points), np.std(points) / np.sqrt(len(points))) if len(points) else (np.nan, np.nan)
    all_inside = np.concatenate(inside) if inside else np.array([])
    phase = (time - results.T0 + results.period / 2) % results.period - results.period / 2
    outside = flux[np.abs(phase) > duration]
    results.duration = duration
    results.transit_depths = depths
    results.transit_depths_uncertainties = errors
    results.depth_mean_even = parity["even"]
    results.depth_mean_odd = parity["odd"]
    results.odd_even_mismatch = abs(parity["odd"][0] - parity["even"][0]) / np.hypot(parity["odd"][1], parity["even"][1])
    results.distinct_transit_count = int(sum(len(points) > 0 for points in inside))
    if len(all_inside) and len(outside):
        results.snr = (1 - np.mean(all_inside)) / np.std(outside) * np.sqrt(len(all_inside))
    return results
