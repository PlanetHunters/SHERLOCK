"""Vetting report of one EMLS run: ``emls_report.pdf`` (A4 landscape) in the run's object_dir.

It gathers on a few dense pages what a vetter needs to judge the selected moon hypothesis:

1. summary: planet and search parameters, the decision level, the false-alarm probabilities (Gumbel fit,
   bootstrap upper value, empirical count) with the null histogram, the SNR spectrum and map, the warnings
   EMLS logged, and a table of flags (each with its value, threshold and OK/WARN);
2. the moon parameters of the best hypothesis drawn with the run's values (`parameter_figure`);
3. the folded transit in one row: the planet fold alone, the moon stacked alone, and planet plus moon on
   the same data, each with its residuals;
4. timing and noise: the O-C of the fitted epoch times with their precision and the timing prior, the TTV
   periodogram, the moon SNR of each epoch with and without it, and the red-noise measurement;
5. every single transit in the same row of three (planet | moon | planet + moon, with residuals), with the
   nominal and fitted T0, the rejected epochs marked with the reason, the planet transit shaded and the
   data gaps marked.

Everything comes from the state the run leaves on the `ExoMoonLeastSquares` object (the ``report_*``
attributes the stages keep when `run` is asked for the report) and from its results; the report computes
no search quantity again, it only measures the vetting flags below. The moon model is always drawn as the
moving-moon model EMLS fits (the moon followed through each transit, with the planet wobble), never as a box.

The report must never break a run: `write_report_safely` (and `ExoMoonLeastSquares.write_report`) catch
everything but KeyboardInterrupt, each page is drawn in its own guard and replaced by a short note when it
fails, and the PDF is written to ``<name>.partial`` and moved into place only when complete.
"""
import json
import logging
import os
import textwrap

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Rectangle
from scipy import stats

from sherlockpipe.exomoon.search import MOON_DIP_FRACTION_WARN
from sherlockpipe.exomoon.parameter_figure import moon_parameter_values, moon_parameters_figure
from sherlockpipe.exomoon.plots import (BIN_COLOR, COLORMAP, DATA_COLOR, INJECTED_COLOR, MODEL_COLOR, NOISE_COLOR,
                                        PLANET_COLOR, REFERENCE_COLOR, binned)

REPORT_NAME = "emls_report.pdf"
PAGE_SIZE = (11.69, 8.27)  # A4 landscape, inches
METHOD_NAME = "MYCROFT"  # the name of the method in the report (the code names it EMLS)
LOGO_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resources", "images",
                         "mycroft.png")
_LOGO = []

# --- Decision levels (paper, sec:significance; the catalog driver search_two_step_catalog.sh) ----------------------
# A pre-candidate has an SNR at or above the floor the catalog search uses to decide whether to run the nulls.
SNR_PRE_CANDIDATE = 5.0
# A candidate is a pre-candidate whose bootstrap upper false-alarm probability is below the detection threshold.
FAP_CANDIDATE = 0.01
# A weak candidate is a pre-candidate with 0.01 <= FAP_upper < 0.05, the threshold of the catalog's weak list.
FAP_WEAK = 0.05

# --- Vetting flag thresholds ----------------------------------------------------------------------------------------
# A gap longer than this splits the data into segments whose edges the detrending handles badly (ramps, steps):
# longer than the 1-2 cadences lost at a Kepler momentum dump, shorter than a monthly downlink (about 1 d).
GAP_MIN_DAYS = 0.25
# A moon dip closer than this to a segment edge (start or end of the data or of a gap) is flagged: the biweight
# detrending is one-sided there, and thermal ramps after a gap last up to about a day in Kepler data. The moon
# transit duration is used instead when longer, so the whole dip has data on both sides.
EDGE_MIN_DAYS = 1.0
# Width in days on each side of a gap over which the undetrended flux step across it is measured.
STEP_WIDTH_DAYS = 0.5
# A flux step across a nearby gap larger than this many moon depths is more than the signal itself, which the
# detrending then has to remove exactly for the dip to be real.
STEP_WARN_MOON_DEPTHS = 1.0
# The fraction of the moon template inside the planet transit window (+-T14/2 of the fitted planet times) above
# which the signal rests mostly on the planet subtraction rather than on dips outside the transit.
IN_TRANSIT_WARN = 0.5
# Fraction of the moon signal that the planet fold fit absorbs (B3 test of EMLS): above this the planet model and the
# moon are degenerate; above 1 the injection test is outside its linear range and the value is not meaningful.
ABSORBED_WARN = 0.5
# Planet depth correction fitted with the best moon, relative to the moon depth: a correction this large means the
# planet model moved as much as the moon signal.
DEPTH_CORRECTION_MOON_WARN = 0.5
# The same correction relative to the planet depth: a few per cent is more than spots or dilution change a depth.
DEPTH_CORRECTION_PLANET_WARN = 0.05
# Epoch timing scatter (RMS of the fitted planet mid-times about their mean) over the median timing precision: a
# well-fitted planet scatters about 1; more than this means the epoch times, hence the subtraction, are unreliable.
TTV_SCATTER_WARN = 3.0
# Fewer used epochs than this cannot constrain a moon period (the phases are then free for every period).
MIN_EPOCHS = 3
# More than this fraction of the epochs in the data span rejected by the planet stage.
DROPPED_WARN = 0.25
# Share of the epochs whose moon window overlaps the planet transit at all (EMLS planet_overlap_fraction).
OVERLAP_WARN = 0.5
# Red-noise factor beta above which the light curve is far from white noise on the moon time scale.
RED_NOISE_WARN = 1.5
# An alias within this SNR of the selected period leaves the period unidentified (EMLS audit item H9).
ALIAS_SNR_MARGIN = 1.0
# EMLS moon timing model accuracy (check_model_validity): above this the timing errors reach a tenth of T14.
EPSILON_WARN = 0.1

# --- Style -----------------------------------------------------------------------------------------------------------
REPORT_RC = {
    'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'legend.fontsize': 6.5, 'axes.linewidth': 0.7, 'lines.linewidth': 1.2, 'lines.markersize': 3,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.major.size': 3, 'ytick.major.size': 3,
    'legend.framealpha': 0.85, 'legend.edgecolor': '0.7', 'axes.titlepad': 3,
}
OK_FILL, WARN_FILL, INFO_FILL = '#d9f0e3', '#fbd9c4', '#eceff3'
REJECTED_FILL = '#fde8e0'
GAP_COLOR = '0.55'
INK = '#1f2933'
MUTED = '#6b7785'
EPOCHS_PER_PAGE = 12


def _finite(value):
    try:
        return value is not None and bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _radius_text(emls):
    """The measured moon radius with its 1-sigma error, or a 2-sigma upper limit when the data show no moon dip."""
    radius = getattr(emls, "best_snr_radius", None)
    err = getattr(emls, "best_snr_radius_err", None)
    upper = getattr(emls, "best_snr_radius_upper", None)
    if _finite(radius) and float(radius) > 0:
        return f"{float(radius):.2f} +- {_fmt(err, '.2f')} R_earth" if _finite(err) else f"{float(radius):.2f} R_earth"
    if _finite(upper):
        return f"no dip, < {float(upper):.2f} R_earth (2 sigma)"
    return "n/a"


def _fmt(value, spec=".3g", none="n/a"):
    if value is None:
        return none
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    try:
        return format(float(value), spec) if np.isfinite(float(value)) else none
    except (TypeError, ValueError):
        return str(value)


def _ppm(flux):
    return (np.asarray(flux, dtype=float) - 1) * 1e6


# ======================================================================================================================
# Measurements: pure functions, tested without the search.
# ======================================================================================================================

def detection_snr(emls):
    """The SNR the decision is made on: the detection statistic, the moving-moon SNR the nulls calibrate."""
    value = getattr(emls, "detection_statistic", None)
    return value if _finite(value) else getattr(emls, "max_snr", None)


def detection_fap(emls):
    """The false-alarm probability the decision is made on: fap_combined (photometry or the planet-timing check,
    as `detected`) when there is one, else fap_upper."""
    value = getattr(emls, "fap_combined", None)
    return value if _finite(value) else getattr(emls, "fap_upper", None)


def decision_level(snr, fap_upper, snr_floor=SNR_PRE_CANDIDATE, fap_candidate=FAP_CANDIDATE, fap_weak=FAP_WEAK):
    """Return the decision level of a search: 'candidate', 'weak candidate', 'pre-candidate' or 'none'.

    With nulls (a false-alarm probability given) the probability alone decides: a candidate below fap_candidate, a
    weak candidate below fap_weak, 'none' otherwise (the SNR floor of the template search, 2026-12-09, no longer
    applies: the nulls calibrate the SNR). Without nulls a search with SNR >= snr_floor is a 'pre-candidate', whose
    significance is not measured.
    """
    if not _finite(snr):
        return "none"
    if not _finite(fap_upper):
        return "pre-candidate" if float(snr) >= snr_floor else "none"
    if float(fap_upper) < fap_candidate:
        return "candidate"
    if float(fap_upper) < fap_weak:
        return "weak candidate"
    return "none"


def data_gaps(time, min_gap=GAP_MIN_DAYS):
    """Return the gaps longer than min_gap as (last time before, first time after), in time order."""
    time = np.asarray(time, dtype=float)
    time = np.sort(time[np.isfinite(time)])
    if len(time) < 2:
        return []
    index = np.flatnonzero(np.diff(time) > min_gap)
    return [(float(time[i]), float(time[i + 1])) for i in index]


def edge_distance(moment, time, min_gap=GAP_MIN_DAYS):
    """Return (distance in days, kind, gap) from a moment to the nearest segment edge of the data.

    The edges are the start and the end of the data and both sides of every gap longer than min_gap.
    kind is 'data start', 'data end', 'after a gap' (the segment the moment is in starts at the gap),
    'before a gap' or 'inside a gap' (distance 0); gap is (before, after) of that gap, or None.
    """
    time = np.asarray(time, dtype=float)
    time = np.sort(time[np.isfinite(time)])
    if len(time) == 0 or not _finite(moment):
        return np.inf, None, None
    moment = float(moment)
    candidates = [(abs(moment - time[0]), "data start", None), (abs(time[-1] - moment), "data end", None)]
    for before, after in data_gaps(time, min_gap):
        if before < moment < after:
            return 0.0, "inside a gap", (before, after)
        candidates.append((abs(moment - after), "after a gap", (before, after)))
        candidates.append((abs(before - moment), "before a gap", (before, after)))
    if moment < time[0] or moment > time[-1]:
        return 0.0, "outside the data", None
    return min(candidates, key=lambda item: item[0])


def flux_step(time, flux, gap, width=STEP_WIDTH_DAYS, min_points=5):
    """Return the flux change across a gap: the median within width after it minus that before it.

    Returns (step, error) in relative flux, or (None, None) with fewer than min_points on a side.
    The error is the scatter of both sides (1.4826 MAD) over the square root of their point counts.
    """
    time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
    before, after = gap
    left = flux[(time >= before - width) & (time <= before) & np.isfinite(flux)]
    right = flux[(time >= after) & (time <= after + width) & np.isfinite(flux)]
    if len(left) < min_points or len(right) < min_points:
        return None, None
    scatter = 1.4826 * np.median(np.abs(np.concatenate([left - np.median(left), right - np.median(right)])))
    error = float(scatter * np.sqrt(1 / len(left) + 1 / len(right)))
    return float(np.median(right) - np.median(left)), error


def in_transit_fraction(time, model, planet_mid_times, duration):
    """Return the fraction of the moon template depth that falls within +-duration/2 of the planet mid-times.

    The template depth (1 - model) is summed over the observed points, so it weighs what the search
    actually fits. Returns None when the template has no depth at the points.
    """
    time, model = np.asarray(time, dtype=float), np.asarray(model, dtype=float)
    depth = np.clip(1 - model, 0, None)
    total = float(np.sum(depth))
    if not total > 0:
        return None
    mids = np.asarray(planet_mid_times, dtype=float)
    if len(mids) == 0:
        return 0.0
    inside = np.min(np.abs(time[:, None] - mids[None, :]), axis=1) < duration / 2
    return float(np.sum(depth[inside]) / total)


def timing_scatter(offsets, precisions):
    """Return (RMS about the mean, median precision, their ratio) of epoch timing offsets, any unit.

    Only epochs with a finite offset and a finite positive precision count; None values without at
    least two of them.
    """
    pairs = [(float(o), float(p)) for o, p in zip(offsets or [], precisions or [])
             if _finite(o) and _finite(p) and float(p) > 0]
    if len(pairs) < 2:
        return None, None, None
    values = np.array([o for o, _ in pairs])
    precision = float(np.median([p for _, p in pairs]))
    rms = float(np.std(values))
    return rms, precision, rms / precision if precision > 0 else None


def empirical_false_alarm(snr, null_snrs):
    """Return (k, N, (k + 1) / (N + 1), largest null) for the finite nulls, k the count at or above snr."""
    nulls = np.array([float(v) for v in (null_snrs or []) if _finite(v)])
    if len(nulls) == 0 or not _finite(snr):
        return None, len(nulls), None, (float(np.max(nulls)) if len(nulls) else None)
    k = int(np.sum(nulls >= float(snr)))
    return k, len(nulls), (k + 1) / (len(nulls) + 1), float(np.max(nulls))


# ======================================================================================================================
# Derived quantities of one run
# ======================================================================================================================

def _planet_mid_times(emls):
    try:
        return [float(t) for t in emls.planet_mid_times()]
    except Exception:
        return [float(t) for t in getattr(emls, "bary_t0s", [])]


def derive(emls):
    """Measure the vetting quantities of a finished run; every entry is None when it cannot be measured."""
    out = {"epochs": [], "in_transit_fraction": None, "moon_depth": None, "template_depth": None,
           "planet_depth": None, "decision": None, "empirical": (None, 0, None, None), "gaps": []}
    state = getattr(emls, "report_state", None) or {}
    snr = detection_snr(emls)
    out["decision"] = decision_level(snr, detection_fap(emls))
    out["empirical"] = empirical_false_alarm(snr, getattr(emls, "null_snrs", None))
    if _finite(getattr(emls, "planet_rp_over_rstar", None)):
        out["planet_depth"] = float(emls.planet_rp_over_rstar) ** 2
    moving = getattr(emls, "report_moving", None)
    if moving is not None and len(moving["model"]):
        # The deepest point of the fitted moon model over all epochs.
        out["moon_depth"] = out["template_depth"] = float(1 - np.min(moving["model"]))
    input_curve = getattr(emls, "report_input_curve", None)
    if input_curve is not None:
        out["gaps"] = data_gaps(input_curve[0])
    moon_duration = 2 * (state.get("half_moon_duration") or 0.0)
    near_limit = max(EDGE_MIN_DAYS, moon_duration)
    out["edge_limit"] = near_limit
    centres = list(moving["centres"]) if moving is not None else _planet_mid_times(emls)
    moon_t0s = list(getattr(emls, "recovered_t0s", None) or [])
    stats_list = list(getattr(emls, "epoch_stats", None) or [])
    for i, t0 in enumerate(emls.bary_t0s):
        moon_t0 = moon_t0s[i] if i < len(moon_t0s) else None
        entry = {"t0": float(t0), "planet_mid": float(centres[i]) if i < len(centres) else float(t0),
                 "moon_t0": moon_t0, "moon_t0_real": moon_t0, "shift": 0.0, "edge": None, "edge_kind": None,
                 "step": None, "step_error": None, "in_transit_fraction": None}
        stat = stats_list[i] if i < len(stats_list) else {}
        entry.update(snr=stat.get("snr"), loo_snr=stat.get("loo_snr"),
                     depth=None if stat.get("depth") is None else stat["depth"] / 1e6,
                     in_transit_fraction=stat.get("in_transit_fraction"))
        if input_curve is not None and moon_t0 is not None:
            distance, kind, gap = edge_distance(moon_t0, input_curve[0])
            entry.update(edge=float(distance), edge_kind=kind, near_edge=bool(distance < near_limit))
            if gap is not None:
                entry["step"], entry["step_error"] = flux_step(input_curve[0], input_curve[1], gap)
        out["epochs"].append(entry)
    out["in_transit_fraction"] = getattr(emls, "planet_overlap_fraction", None)
    return out


# ======================================================================================================================
# Flags
# ======================================================================================================================

def _flag(name, value, threshold, warn, note=""):
    """One flag row: warn None gives 'n/a', True 'WARN', False 'OK'."""
    status = "n/a" if warn is None else ("WARN" if warn else "OK")
    return {"name": name, "value": value, "threshold": threshold, "status": status, "note": note}


def compute_flags(emls, derived):
    """Return the flag rows of a run, each {"name", "value", "threshold", "status", "note"}.

    Each flag is computed in its own guard, so a missing quantity gives one 'n/a' row, not a failure.
    """
    rows = []

    def add(builder):
        try:
            rows.append(builder())
        except Exception as error:
            rows.append(_flag(getattr(builder, "__name__", "flag").strip("_").replace("_", " "), "error", "",
                              None, str(error)[:60]))

    snr = getattr(emls, "max_snr", None)
    epochs = derived.get("epochs", [])
    moon_depth = derived.get("moon_depth")

    def single_event():
        loo = getattr(emls, "loo_snr_min", None)
        fraction = getattr(emls, "SINGLE_EVENT_SNR_FRACTION", 0.5)
        flagged = getattr(emls, "single_event", None)
        ratio = float(loo) / float(snr) if _finite(loo) and _finite(snr) and float(snr) > 0 else None
        return _flag("Single event (LOO SNR / SNR)", _fmt(ratio, ".2f") + f" (LOO min {_fmt(loo, '.2f')})",
                     f"< {fraction:g}", flagged, "one epoch carries the signal" if flagged else "")

    def epoch_count():
        used = len(emls.bary_t0s)
        return _flag("Epochs used", str(used), f">= {MIN_EPOCHS}", used < MIN_EPOCHS,
                     "too few epochs to constrain a moon period" if used < MIN_EPOCHS else "")

    def strongest_epoch():
        valid = [e for e in epochs if _finite(e.get("snr"))]
        if not valid or not _finite(snr) or float(snr) <= 0:
            return _flag("Strongest epoch / total SNR", "n/a", "", None)
        best = max(valid, key=lambda e: e["snr"])
        share = float(best["snr"]) / float(snr)
        expected = 1 / np.sqrt(len(emls.bary_t0s)) if emls.bary_t0s else 1.0
        return _flag("Strongest epoch / total SNR", f"{share:.2f} (T0 {best['t0']:.2f})",
                     f"<= 1 (even {expected:.2f})", share > 1.0,
                     "one epoch alone beats the stack" if share > 1.0 else "")

    def in_transit():
        fraction = derived.get("in_transit_fraction")
        return _flag("Moon signal in transit (T14)", _fmt(fraction, ".2f"), f"<= {IN_TRANSIT_WARN:g}",
                     None if fraction is None else fraction > IN_TRANSIT_WARN,
                     "signal rests on the planet subtraction" if fraction is not None and fraction > IN_TRANSIT_WARN
                     else "")

    def absorbed():
        value = getattr(emls, "absorbed_fraction", None)
        warn = None if value is None else (value > ABSORBED_WARN or value < 0)
        note = ("above 1: outside the linear range, not meaningful" if _finite(value) and value > 1 else
                "planet fit absorbs the moon" if warn else "")
        return _flag("Absorbed fraction", _fmt(value, ".2f"), f"0-{ABSORBED_WARN:g}", warn,
                     note)

    def mean_depth_correction():
        """The mean planet depth correction per epoch fitted with the best moon (ppm), or None."""
        depths = [d["depth_ppm"] for d in (getattr(emls, "planet_epoch_depths", None) or []) if _finite(d["depth_ppm"])]
        return float(np.mean(depths)) if depths else None

    def depth_correction_moon():
        value = mean_depth_correction()
        if not _finite(value) or not _finite(moon_depth) or moon_depth <= 0:
            return _flag("Depth correction / moon depth", f"{_fmt(value, '+.0f')} ppm", "", None)
        ratio = abs(float(value)) / (moon_depth * 1e6)
        return _flag("Depth correction / moon depth", f"{ratio:.2f} ({float(value):+.0f} ppm)",
                     f"<= {DEPTH_CORRECTION_MOON_WARN:g}", ratio > DEPTH_CORRECTION_MOON_WARN)

    def depth_correction_planet():
        value = mean_depth_correction()
        depth = derived.get("planet_depth")
        if not _finite(value) or not _finite(depth) or depth <= 0:
            return _flag("Depth correction / planet depth", "n/a", "", None)
        ratio = abs(float(value)) / (depth * 1e6)
        return _flag("Depth correction / planet depth", f"{ratio:.3f}", f"<= {DEPTH_CORRECTION_PLANET_WARN:g}",
                     ratio > DEPTH_CORRECTION_PLANET_WARN)

    def shape_correction():
        value = getattr(emls, "planet_shape_correction_large", None)
        corrections = getattr(emls, "planet_shape_corrections", None) or {}
        b2 = corrections.get("impact_squared")
        limit = getattr(emls, "MAX_LINEAR_IMPACT_SQUARED_CORRECTION", 0.1)
        return _flag("Shape correction |d b^2|", _fmt(b2, "+.3f"), f"<= {limit:g}", value)

    def shape_check():
        check = getattr(emls, "planet_shape_check", None)
        if not check:
            return _flag("Planet shape check", "n/a", "p >= 1e-3", None)
        return _flag("Planet shape check", f"p = {check['p_value']:.1e}", "p >= 1e-3",
                     not check["ok"], "residual over the transit: planet model or moon inside")

    def fold_fit():
        status = getattr(emls, "fold_fit_status", None)
        if not status:
            return _flag("Planet fold fit", "not run", "converged", None)
        at_bound = ", ".join(status.get("at_bound") or [])
        bad = not status.get("converged") or bool(at_bound)
        return _flag("Planet fold fit", ("converged" if status.get("converged") else "not converged") +
                     (f", at bound: {at_bound}" if at_bound else ""), "converged, free", bad,
                     "planet model may leave residuals" if bad else "")

    def edges():
        checked = [e for e in epochs if e.get("edge") is not None]
        if not checked:
            return _flag("Moon dip near a data edge", "n/a", "", None)
        near = [e for e in checked if e.get("near_edge")]
        valid = [e for e in checked if _finite(e.get("snr"))]
        strongest = max(valid, key=lambda e: e["snr"]) if valid else None
        strongest_near = bool(strongest is not None and strongest.get("near_edge"))
        closest = min(checked, key=lambda e: e["edge"])
        warn = strongest_near or len(near) > len(checked) / 2
        return _flag("Moon dip near a data edge", f"{len(near)}/{len(checked)} epochs; closest {closest['edge']:.2f} d "
                     f"({closest['edge_kind']})", f"> {derived.get('edge_limit', EDGE_MIN_DAYS):.2f} d", warn,
                     "strongest epoch at an edge" if strongest_near else "")

    def steps():
        candidates = [e for e in epochs if e.get("near_edge") and e.get("step") is not None]
        if not candidates:
            return _flag("Flux step at a nearby gap", "none near a dip", "", False if epochs else None)
        worst = max(candidates, key=lambda e: abs(e["step"]))
        step_ppm = worst["step"] * 1e6
        if _finite(moon_depth) and moon_depth > 0:
            ratio = abs(worst["step"]) / moon_depth
            return _flag("Flux step at gap / moon depth", f"{ratio:.1f} ({step_ppm:+.0f} ppm, "
                         f"T0 {worst['t0']:.1f})", f"<= {STEP_WARN_MOON_DEPTHS:g}", ratio > STEP_WARN_MOON_DEPTHS,
                         "undetrended flux")
        return _flag("Flux step at a nearby gap", f"{step_ppm:+.0f} ppm", "", None)

    def timing():
        precisions = getattr(emls, "ttv_precisions", None)
        ttvs = getattr(emls, "ttvs", None)
        rms, precision, ratio = timing_scatter(ttvs, precisions)
        if ratio is None:
            return _flag("Timing scatter / precision", "n/a", f"<= {TTV_SCATTER_WARN:g}", None)
        return _flag("Timing scatter / precision", f"{ratio:.1f} ({rms * 1440:.1f} / {precision * 1440:.1f} min)",
                     f"<= {TTV_SCATTER_WARN:g}", ratio > TTV_SCATTER_WARN, "fitted planet mid-times")

    def coverage():
        in_span = len(getattr(emls, "input_t0s", None) or [])
        dropped = len(getattr(emls, "epochs_dropped_fit", []) or []) + \
            len(getattr(emls, "epochs_dropped_coverage", []) or [])
        flagged = len(getattr(emls, "epochs_flagged_rms", []) or []) + len(getattr(emls, "epochs_flagged_rp", []) or [])
        used = len(emls.bary_t0s)
        candidates = used + dropped
        share = dropped / candidates if candidates else 0.0
        return _flag("Epochs rejected (planet stage)", f"{dropped}/{candidates} (in span {in_span}, "
                     f"flagged {flagged})", f"<= {DROPPED_WARN:.0%}", share > DROPPED_WARN)

    def period_constrained():
        value = getattr(emls, "period_constrained", None)
        return _flag("Period constrained (tau)", _fmt(getattr(emls, "best_tau", None), ".3f") + " d",
                     ">= T14/4", None if value is None else not value)

    def aliases():
        family = getattr(emls, "aliases", None) or []
        close = [a for a in family if (a["k"] != 0 or a["mirror"]) and a.get("snr_below_best") is not None
                 and a["snr_below_best"] < ALIAS_SNR_MARGIN]
        text = ", ".join(f"{'m' if a['mirror'] else ''}k={a['k']} {a['period']:.3f} d" for a in close[:3])
        return _flag("Aliases within 1 SNR", f"{len(close)}" + (f": {text}" if text else ""), "0",
                     None if not family else bool(close), "period not identified among them" if close else "")

    def red_noise():
        value = getattr(emls, "red_noise_factor", None)
        return _flag("Red-noise factor beta", _fmt(value, ".2f"), f"<= {RED_NOISE_WARN:g}",
                     None if not _finite(value) else value > RED_NOISE_WARN, "SNR already divided by it")

    def radius_range():
        above = getattr(emls, "best_snr_radius_above_range", None)
        below = getattr(emls, "best_snr_radius_below_range", None)
        tidal = getattr(emls, "best_snr_radius_above_tidal_survival", None)
        retro = getattr(emls, "best_snr_radius_above_tidal_survival_retrograde", None)
        notes = [n for n, v in (("above the searched range", above), ("below the searched range", below),
                                ("above prograde tidal survival", tidal), ("above retrograde survival", retro)) if v]
        radius = getattr(emls, "best_snr_radius", None)
        if _finite(radius) and float(radius) <= 0:
            notes.insert(0, "no moon dip measured")
        return _flag("Moon radius plausible", _radius_text(emls), "in range, survives", bool(notes), "; ".join(notes))

    def moon_dip():
        share, dip = getattr(emls, "moon_dip_fraction", None), getattr(emls, "moon_dip_snr", None)
        if not _finite(share):
            return _flag("Signal from the moon dip", "n/a", f">= {MOON_DIP_FRACTION_WARN:.0%}", None, "")
        return _flag("Signal from the moon dip", f"{float(share):.0%} (dip alone SNR {_fmt(dip, '.2f')})",
                     f">= {MOON_DIP_FRACTION_WARN:.0%}", float(share) < MOON_DIP_FRACTION_WARN,
                     "rest from the planet wobble: planet shifts, not a dip" if float(share) < MOON_DIP_FRACTION_WARN
                     else "")

    def gumbel_fit():
        rejected = getattr(emls, "null_fit_rejected", None)
        extrapolated = getattr(emls, "fap_extrapolated", None)
        notes = (["FAP extrapolated past the largest null"] if extrapolated else [])
        return _flag("Gumbel fit (Anderson-Darling)", "rejected" if rejected else
                     ("accepted" if rejected is not None else "n/a"), "accepted", rejected, "; ".join(notes))

    def scrambled():
        passed = getattr(emls, "scramble_passed", None)
        fap = getattr(emls, "scramble_fap_upper", None)
        return _flag("Scrambled nulls", "not run" if passed is None else f"FAP_upper {_fmt(fap, '.2g')}",
                     f"< {getattr(emls, 'fap_threshold', FAP_CANDIDATE):g}", None if passed is None else not passed,
                     "real planet residuals reproduce it" if passed is False else "")

    def model_validity():
        validity = getattr(emls, "model_validity", None) or {}
        epsilon = validity.get("epsilon")
        return _flag("Moon timing model epsilon", _fmt(epsilon, ".2f"), f"<= {EPSILON_WARN:g}",
                     None if epsilon is None else epsilon > EPSILON_WARN)

    def rms_flags():
        rms = getattr(emls, "epochs_flagged_rms", []) or []
        rp = getattr(emls, "epochs_flagged_rp", []) or []
        return _flag("Epochs flagged (RMS, rp bound)", f"{len(rms)}, {len(rp)}", "0, 0",
                     bool(rms or rp))

    def logged_warnings():
        messages = getattr(emls, "report_warnings", None)
        if messages is None:
            return _flag(f"Warnings logged by {METHOD_NAME}", "n/a", "0", None)
        return _flag(f"Warnings logged by {METHOD_NAME}", str(len(messages)), "0", bool(messages), "listed on page 1")

    for builder in (single_event, epoch_count, strongest_epoch, edges, steps, in_transit, absorbed,
                    depth_correction_moon, depth_correction_planet, shape_correction, shape_check, fold_fit, rms_flags,
                    timing, coverage, period_constrained, aliases, red_noise, radius_range, moon_dip, gumbel_fit, scrambled,
                    model_validity, logged_warnings):
        add(builder)
    return rows


def planet_fit_alert(emls):
    """Return the banner text when the planet fold fit stopped at a bound or did not converge, else None.

    The moon is searched in what is left after the planet is subtracted, so a planet fitted with a
    bound active leaves residuals that the search can take for a moon: on Kepler-896 b the T14 bound
    kept the fit at 8.5 h against the 16.6 h of the transit and the edges left behind gave a moon at
    SNR 10. The banner is on every page so it is not read as one flag among many.
    """
    status = getattr(emls, "fold_fit_status", None)
    if not status:
        return None
    at_bound = list(status.get("at_bound") or [])
    if status.get("converged", True) and not at_bound:
        return None
    reason = ("did not converge" if not status.get("converged", True) else "") + \
        (" and " if not status.get("converged", True) and at_bound else "") + \
        (f"stopped at its bound in {', '.join(at_bound)}" if at_bound else "")
    t14 = getattr(emls, "planet_duration", None)
    catalog = getattr(emls, "catalog_planet_duration", None)
    durations = f" (T14 {24 * t14:.1f} h fitted, {24 * catalog:.1f} h input)" if _finite(t14) and _finite(catalog) \
        and catalog > 0 else ""
    return (f"PLANET FIT {reason.upper()}{durations}: the planet may not be subtracted correctly, so the moon "
            f"signal may be a planet residual. Check the folded-transit page, panel (a), before reading any moon result.")


# ======================================================================================================================
# Pages
# ======================================================================================================================

def _logo():
    """The MYCROFT logo as an image array, read once; None when it cannot be read (the page is drawn without it)."""
    if not _LOGO:
        try:
            import matplotlib.image as mpimg
            _LOGO.append(mpimg.imread(LOGO_PATH))
        except Exception:
            logging.warning("%s report: logo %s not readable, pages drawn without it", METHOD_NAME, LOGO_PATH)
            _LOGO.append(None)
    return _LOGO[0]


def _page(title, emls, derived):
    fig = Figure(figsize=PAGE_SIZE)
    name = os.path.basename(os.path.normpath(emls.object_dir)) if emls.object_dir else f"{METHOD_NAME} run"
    level = (derived or {}).get("decision") or "n/a"
    logo, title_x = _logo(), 0.012
    if logo is not None:
        try:
            # Outside the page grids (top 0.93), so no section moves; _add_alert leaves it in the header.
            logo_ax = fig.add_axes([0.004, 0.948, 0.03, 0.05], label="logo")
            logo_ax.imshow(logo)
            logo_ax.set_axis_off()
            title_x = 0.04
        except Exception:
            logging.warning("%s report: logo not drawn", METHOD_NAME)
    fig.text(title_x, 0.975, f"{name}  ·  {METHOD_NAME} vetting report  ·  {title}", fontsize=11, weight='bold',
             color=INK, va='top')
    colour = {"candidate": WARN_FILL, "weak candidate": '#fdeccc'}.get(level, INFO_FILL)
    fig.text(0.988, 0.975, f"decision: {level}", fontsize=10, weight='bold', color=INK, va='top', ha='right',
             bbox=dict(boxstyle='round,pad=0.3', facecolor=colour, edgecolor='0.6', linewidth=0.6))
    return fig


ALERT_TOP = 0.95      # top of the planet-fit banner (figure fraction)
ALERT_SPACE = 0.935   # the page content is compressed below this height when the banner is drawn


def _add_alert(fig, alert):
    """Draw the planet-fit banner under the page title, moving the page content down to make room."""
    for ax in fig.axes:
        if ax.get_label() == "logo":  # the header logo stays where it is
            continue
        box = ax.get_position()
        ax.set_position([box.x0, box.y0 * ALERT_SPACE, box.width, box.height * ALERT_SPACE])
    for text in fig.texts:
        x, y = text.get_position()
        if y < ALERT_TOP:
            text.set_position((x, y * ALERT_SPACE))
    fig.text(0.5, ALERT_TOP, textwrap.fill(alert, 165), fontsize=8, weight='bold', color='#8a1c00', va='top',
             ha='center', bbox=dict(boxstyle='round,pad=0.35', facecolor=WARN_FILL, edgecolor='#c0392b',
                                    linewidth=1.2))


def _style(ax):
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.tick_params(which='both', top=True, right=True)


def _note_axis(ax, text):
    ax.set_axis_off()
    ax.text(0.5, 0.5, textwrap.fill(text, 60), ha='center', va='center', fontsize=7, color=MUTED,
            transform=ax.transAxes)


def _kv_block(ax, title, rows, value_x=0.52):
    """Key-value rows drawn as text in an axis without frame, from the top."""
    ax.set_axis_off()
    ax.text(0, 1, title, weight='bold', fontsize=8.5, color=INK, va='top', transform=ax.transAxes)
    step = min(0.075, 0.92 / max(len(rows), 1))
    for i, (key, value) in enumerate(rows):
        y = 0.92 - i * step
        ax.text(0, y, key, fontsize=6.5, color=MUTED, va='top', transform=ax.transAxes)
        ax.text(value_x, y, textwrap.shorten(str(value), 34, placeholder="..."), fontsize=6.5, color=INK, va='top',
                transform=ax.transAxes)


def _flag_table(ax, rows):
    ax.set_axis_off()
    columns = (0.0, 0.285, 0.625, 0.765)
    headers = ("Flag", "Value", "Threshold", "Status")
    step = min(0.042, 0.97 / (len(rows) + 1))
    for x, header in zip(columns, headers):
        ax.text(x, 1, header, weight='bold', fontsize=7, color=INK, va='top', transform=ax.transAxes)
    for i, row in enumerate(rows):
        y = 1 - (i + 1) * step
        fill = {"WARN": WARN_FILL, "OK": OK_FILL}.get(row["status"], INFO_FILL)
        ax.add_patch(Rectangle((columns[3] - 0.005, y - step * 0.85), 0.24, step * 0.9, transform=ax.transAxes,
                               facecolor=fill, edgecolor='none'))
        if i % 2 == 0:
            ax.add_patch(Rectangle((0, y - step * 0.85), columns[3] - 0.01, step * 0.9, transform=ax.transAxes,
                                   facecolor='#f5f6f8', edgecolor='none'))
        ax.text(columns[0], y, textwrap.shorten(row["name"], 48, placeholder="..."), fontsize=6.3, color=INK,
                va='top', transform=ax.transAxes)
        ax.text(columns[1], y, textwrap.shorten(str(row["value"]), 46, placeholder="..."), fontsize=6.3, color=INK,
                va='top', transform=ax.transAxes)
        ax.text(columns[2], y, textwrap.shorten(str(row["threshold"]), 22, placeholder="..."), fontsize=6.3,
                color=MUTED, va='top', transform=ax.transAxes)
        status = row["status"] + (f" · {row['note']}" if row.get("note") and row["status"] == "WARN" else "")
        ax.text(columns[3], y, textwrap.shorten(status, 25, placeholder="..."), fontsize=6.3,
                weight='bold' if row["status"] == "WARN" else 'normal', color=INK, va='top', transform=ax.transAxes)


def _epoch_lists(emls):
    dropped = []
    for epoch in getattr(emls, "epochs_dropped_fit", []) or []:
        dropped.append((epoch["t0"], "fit " + ("not converged" if not epoch.get("converged") else
                                               "at bound: " + ", ".join(epoch.get("at_bound") or []))))
    for epoch in getattr(emls, "epochs_dropped_coverage", []) or []:
        dropped.append((epoch["t0"], f"coverage {epoch['points']}/{epoch['expected']:.0f} pts"))
    return sorted(dropped)


def summary_page(emls, derived):
    fig = _page("summary", emls, derived)
    grid = GridSpec(2, 4, figure=fig, left=0.012, right=0.985, top=0.93, bottom=0.05, wspace=0.3, hspace=0.16,
                    width_ratios=[1, 1, 1, 1.15], height_ratios=[1, 1.45])
    state = getattr(emls, "report_state", None) or {}
    fold = getattr(emls, "report_fold", None) or {}
    guess, theta = fold.get("guess"), fold.get("theta")
    in_span = len(getattr(emls, "input_t0s", None) or [])
    dropped = _epoch_lists(emls)
    planet_rows = [
        ("Period", f"{emls.planet_period:.5f} d"),
        ("T0", f"{emls.planet_t0:.4f} d"),
        ("T14 input -> fit", f"{guess[1] * 24:.2f} -> {theta[1] * 24:.2f} h" if guess else
         f"{emls.planet_duration * 24:.2f} h"),
        ("b input -> fit", f"{guess[2]:.2f} -> {theta[2]:.2f}" if guess else _fmt(emls.planet_impact_param, ".2f")),
        ("Rp/R* (depth)", f"{_fmt(emls.planet_rp_over_rstar, '.4f')} ({_fmt((derived['planet_depth'] or np.nan) * 1e6, '.0f')} ppm)"),
        ("Rp, mass used", f"{emls.planet_radius:.2f} R_earth, {emls.planet_mass:.1f} M_earth"),
        ("a/R*, e", f"{_fmt(emls.planet_a_over_rstar, '.1f')}, {_fmt(emls.planet_ecc, '.2f')}"),
        ("Star M, R, LD", f"{emls.star_mass:.2f} M_sun, {emls.star_radius:.2f} R_sun, "
                          f"{', '.join(f'{u:.2f}' for u in emls.ab)}"),
        ("Exposure", f"{_fmt(emls.exposure_time * 1440 if _finite(emls.exposure_time) else None, '.1f')} min "
                     f"({getattr(emls, 'exposure_source', '') or ''})"),
        ("Epochs span/used", f"{in_span} / {len(emls.bary_t0s)}"),
        ("Rejected", "; ".join(f"{t0:.1f} {why}" for t0, why in dropped[:3]) or "none"),
        ("Detrending", f"biweight {emls.detrend_window:.2f} d, mask {emls.resolved_detrend_mask()}"
         if emls.detrend_window is not None else "input curve"),
    ]
    _kv_block(fig.add_subplot(grid[0, 0]), "Planet and data", planet_rows, value_x=0.40)
    moon_duration = 2 * state.get("half_moon_duration", np.nan)
    search_rows = [
        ("Moon period P_m", f"{_fmt(emls.recovered_period, '.4f')} d"),
        ("Phase alpha", f"{_fmt(emls.recovered_alpha, '.2f')} rad"),
        ("Radius", f"{_radius_text(emls)} (range {emls.min_radius:.2f}-{emls.max_radius:.2f})"),
        ("Moon depth (model)", f"{_fmt((derived['moon_depth'] or np.nan) * 1e6, '.0f')} ppm"),
        ("Moon duration", f"{_fmt(moon_duration * 24, '.2f')} h"),
        ("Max offset tau", f"{_fmt(emls.best_tau, '.3f')} d"),
        ("SNR (beta-corrected)", f"{_fmt(detection_snr(emls), '.2f')}"),
        ("beta (measured)", f"{_fmt(emls.red_noise_factor, '.2f')} ({_fmt(emls.red_noise_measured, '.2f')})"),
        ("Mass ratio q", _fmt(None if emls.moving_fit is None else emls.moving_fit["q"], '.3g')),
        ("Grid", "n/a" if not emls.moving_result else
         f"{emls.moving_result['periods']} periods {emls.moving_result['period_range'][0]:.3f}-"
         f"{emls.moving_result['period_range'][1]:.2f} d, {emls.moving_result['hypotheses']} hypotheses"),
    ]
    _kv_block(fig.add_subplot(grid[0, 1]), "Selected moon hypothesis", search_rows, value_x=0.47)
    k, n, empirical, largest = derived["empirical"]
    significance = [
        ("Decision", derived['decision']),
        ("Rule", f"FAP < {FAP_CANDIDATE:g} candidate, < {FAP_WEAK:g} weak (combined with timing)"),
        ("FAP combined (timing)", f"{_fmt(emls.fap_combined, '.3g')} (timing p "
                                  f"{_fmt((emls.moving_timing or {}).get('p'), '.3g')})"),
        ("FAP (Gumbel fit)", _fmt(emls.fap, '.3g')),
        ("FAP upper (boot. 95%)", _fmt(emls.fap_upper, '.3g')),
        ("FAP empirical", f"{_fmt(empirical, '.3g')} (k = {_fmt(k, '.0f')}, N = {n})"),
        ("Largest null SNR", _fmt(largest, '.2f')),
        ("Detected", f"{_fmt(emls.detected)} (< {emls.fap_threshold:g})"),
        ("Scrambled nulls", "not run" if not emls.scramble_snrs else
         f"{len(emls.scramble_snrs)} runs, FAP {_fmt(emls.scramble_fap, '.2g')}, up {_fmt(emls.scramble_fap_upper, '.2g')}"),
    ]
    _kv_block(fig.add_subplot(grid[0, 2]), "Significance", significance, value_x=0.45)
    warnings = list(getattr(emls, "report_warnings", None) or [])
    bottom = GridSpecFromSubplotSpec(1, 2, subplot_spec=grid[1, :3], width_ratios=[2.3, 1], wspace=0.04)
    warn_ax = fig.add_subplot(bottom[1])
    warn_ax.set_axis_off()
    warn_ax.text(0, 1.0, f"Warnings logged by {METHOD_NAME} ({len(warnings)})", weight='bold', fontsize=8.5, color=INK, va='top',
                 transform=warn_ax.transAxes)
    lines = []
    seen = set()
    for message in warnings:
        short = textwrap.shorten(message, 160, placeholder="...")
        if short not in seen:
            seen.add(short)
            lines.extend(textwrap.wrap("- " + short, 58)[:3])
    warn_ax.text(0, 0.95, "\n".join(lines[:40]) or "none", fontsize=5.6, color=INK, va='top',
                 transform=warn_ax.transAxes, linespacing=1.15)
    _flag_table(fig.add_subplot(bottom[0]), compute_flags(emls, derived))
    right = GridSpecFromSubplotSpec(2, 1, subplot_spec=grid[1, 3], hspace=0.45)
    for draw, spec in ((_null_panel, grid[0, 3]), (_spectrum_panel, right[0]), (_epoch_snr_panel, right[1])):
        ax = fig.add_subplot(spec)
        try:
            draw(ax, emls, derived)
        except Exception as error:
            _note_axis(ax, f"panel failed: {error}")
    return [fig]


def _null_panel(ax, emls, derived):
    nulls = np.array([v for v in (emls.null_snrs or []) if _finite(v)], dtype=float)
    snr = detection_snr(emls)
    if len(nulls) < 3:
        _note_axis(ax, "No null searches: the false-alarm probability is not measured (pre-candidate only).")
        return
    loc, scale = stats.gumbel_r.fit(nulls)
    upper = max(snr if _finite(snr) else 0, np.max(nulls)) * 1.12
    ax.hist(nulls, bins=20, density=True, color=NOISE_COLOR, alpha=0.35, edgecolor=NOISE_COLOR, linewidth=0.6,
            label=f"{len(nulls)} null SNRs")
    grid = np.linspace(min(np.min(nulls), loc - 3 * scale), upper, 300)
    ax.plot(grid, stats.gumbel_r.pdf(grid, loc, scale), color=NOISE_COLOR, label="Gumbel fit")
    threshold = stats.gumbel_r.isf(emls.fap_threshold, loc, scale)
    ax.axvline(threshold, color=NOISE_COLOR, linestyle='-.', label=f"FAP {emls.fap_threshold:g}: {threshold:.1f}")
    ax.axvline(np.max(nulls), color=REFERENCE_COLOR, linestyle=':', label=f"largest null {np.max(nulls):.1f}")
    if _finite(snr):
        ax.axvline(snr, color=MODEL_COLOR, linewidth=2, label=f"observed {snr:.2f}")
    ax.set_xlim(grid[0], upper)
    ax.set_xlabel("SNR")
    ax.set_ylabel("Density")
    ax.set_title(f"Nulls: FAP {_fmt(emls.fap, '.2g')}, upper {_fmt(emls.fap_upper, '.2g')}, "
                 f"empirical {_fmt(derived['empirical'][2], '.2g')}")
    ax.legend(loc='upper right', fontsize=5.8)
    _style(ax)


def _spectrum_panel(ax, emls, derived):
    moving = (getattr(emls, "report_state", None) or {}).get("moving_spectrum")
    if moving is None:
        _note_axis(ax, "No moving-moon spectrum.")
        return
    ax.plot(moving["periods"], moving["snr"], color=REFERENCE_COLOR, linewidth=0.6, rasterized=True)
    ax.axvline(moving["period"], color=MODEL_COLOR, linewidth=1.2, label=f"selected {moving['period']:.3f} d")
    for i, alias in enumerate(moving.get("aliases", [])[:6]):
        ax.axvline(alias, color=MODEL_COLOR, linestyle=':', linewidth=0.9, label="sampling aliases" if i == 0 else None)
    nulls = np.array([v for v in (getattr(emls, "null_snrs", None) or []) if _finite(v)], dtype=float)
    if len(nulls) >= 3:
        threshold = stats.gumbel_r.isf(emls.fap_threshold, *stats.gumbel_r.fit(nulls))
        ax.axhline(threshold, color=NOISE_COLOR, linestyle='-.', linewidth=0.9, label=f"SNR at FAP {emls.fap_threshold:g}")
    ax.set_xscale('log')
    ax.set_xlabel("Moon period (d)")
    ax.set_ylabel("Best SNR over phase")
    ax.set_title("Moving-moon SNR spectrum (detection statistic)")
    ax.legend(loc='upper left', fontsize=5.8)
    _style(ax)


def _binned_overlay(ax, x, y, bins, label=None):
    centres, means, errors = binned(x, y, bins)
    if len(centres):
        ax.errorbar(centres, means, yerr=errors, fmt='o', markersize=2.6, color=BIN_COLOR, elinewidth=0.7,
                    markeredgecolor='white', markeredgewidth=0.3, label=label)


def _residual_axis(ax, x, residual, bins, xlabel=None):
    ax.scatter(x, residual, s=1.5, color=DATA_COLOR, alpha=0.5, linewidths=0, rasterized=True)
    _binned_overlay(ax, x, residual, bins)
    ax.axhline(0, color=REFERENCE_COLOR, linewidth=0.7)
    finite = residual[np.isfinite(residual)]
    if len(finite) > 10:
        low, high = np.percentile(finite, [1, 99])
        span = max(high - low, 1e-9)
        ax.set_ylim(low - 0.15 * span, high + 0.15 * span)
    if xlabel:
        ax.set_xlabel(xlabel)
    _style(ax)


def _timing_panel(ax, emls):
    t0s = np.asarray(emls.bary_t0s, dtype=float)
    ttvs = np.asarray(emls.ttvs, dtype=float) * 1440 if len(getattr(emls, "ttvs", []) or []) == len(t0s) else None
    precisions = getattr(emls, "ttv_precisions", None)
    errors = np.array([p * 1440 if _finite(p) else np.nan for p in precisions]) \
        if precisions is not None and len(precisions) == len(t0s) else None
    if ttvs is None:
        _note_axis(ax, "No fitted epoch times.")
        return
    ax.errorbar(t0s, ttvs, yerr=errors, fmt='o', markersize=3.5, color=BIN_COLOR, elinewidth=0.8,
                label="fitted mid-time (precision)")
    measured = getattr(emls, "ttv_measured", None)
    if measured is not None and len(measured) == len(t0s):
        values = np.array([m * 1440 if _finite(m) else np.nan for m in measured])
        ax.plot(t0s, values, 'D', markersize=3, markerfacecolor='none', color=INJECTED_COLOR,
                label="measured without prior")
    centres = getattr(emls, "ttv_prior_centres", None)
    sigmas = getattr(emls, "ttv_prior_sigmas", None)
    if centres is not None and len(centres) == len(t0s):
        centre = np.asarray(centres, dtype=float) * 1440
        ax.plot(t0s, centre, '-', color=REFERENCE_COLOR, linewidth=0.8, label="prior centre (timing model)")
        if sigmas is not None and len(sigmas) == len(t0s):
            width = np.array([s * 1440 if _finite(s) else np.nan for s in sigmas])
            ax.fill_between(t0s, centre - width, centre + width, color=REFERENCE_COLOR, alpha=0.1, linewidth=0,
                            label="prior width")
    for t0, why in _epoch_lists(emls):
        ax.axvline(t0, color=MODEL_COLOR, linestyle=':', linewidth=0.8)
    rms, precision, ratio = timing_scatter(emls.ttvs, precisions)
    ax.axhline(0, color=REFERENCE_COLOR, linewidth=0.6)
    spread = np.abs(ttvs) + (np.nan_to_num(errors) if errors is not None else 0)
    if len(spread) and np.nanmax(spread) > 0:
        limit = 1.3 * np.nanmax(spread)
        ax.set_ylim(-limit, limit)
    model = (getattr(emls, "ttv_model", None) or {}).get("name")
    width = getattr(emls, "ttv_prior_width_used", None)
    excess = getattr(emls, "ttv_excess_used", None)
    ax.set_title(f"O-C of the fitted epoch times: RMS {_fmt(rms * 1440 if rms else None, '.1f')} min, median precision "
                 f"{_fmt(precision * 1440 if precision else None, '.1f')} min (x{_fmt(ratio, '.1f')}); timing model "
                 f"{model or 'n/a'}; moon-TTV prior width {_fmt(width * 1440 if _finite(width) else None, '.1f')} min"
                 f", excess {_fmt(excess * 1440 if _finite(excess) else None, '.1f')} min")
    ax.set_xlabel("Planet mid-transit (d)")
    ax.set_ylabel("Offset (min)")
    ax.legend(loc='best', fontsize=5.8)
    _style(ax)


def _epoch_snr_panel(ax, emls, derived):
    epochs = derived["epochs"]
    if not epochs:
        _note_axis(ax, "No epoch statistics.")
        return
    index = np.arange(len(epochs))
    snr = np.array([e["snr"] if _finite(e.get("snr")) else np.nan for e in epochs])
    loo = np.array([e["loo_snr"] if _finite(e.get("loo_snr")) else np.nan for e in epochs])
    ax.bar(index - 0.2, snr, width=0.4, color=MODEL_COLOR, alpha=0.8, label="epoch SNR (that epoch alone)")
    ax.bar(index + 0.2, loo, width=0.4, color=REFERENCE_COLOR, alpha=0.5, label="SNR without that epoch")
    if _finite(emls.max_snr):
        ax.axhline(emls.max_snr, color=MODEL_COLOR, linestyle='--', linewidth=0.9, label=f"total {emls.max_snr:.2f}")
        ax.axhline(emls.SINGLE_EVENT_SNR_FRACTION * emls.max_snr, color=NOISE_COLOR, linestyle='-.', linewidth=0.9,
                   label="single-event limit")
    for i, e in enumerate(epochs):
        if e.get("near_edge"):
            ax.text(i, 0, "edge", rotation=90, fontsize=5.5, ha='center', va='bottom', color=INK)
    ax.set_xticks(index)
    ax.set_xticklabels([f"{e['t0']:.0f}" for e in epochs], rotation=45 if len(epochs) > 8 else 0, fontsize=5.8)
    ax.set_xlabel("Planet epoch (d); 'edge' = moon dip near a data edge")
    ax.set_ylabel("SNR")
    depths = getattr(emls, "planet_epoch_depths", None)
    extra = ""
    if depths:
        values = [d["depth_ppm"] for d in depths]
        extra = f"; per-epoch planet depth corrections {np.mean(values):+.0f} +- {np.std(values):.0f} ppm"
    ax.set_title("Moon signal per epoch" + extra)
    ax.legend(loc='upper right', fontsize=5.8)
    _style(ax)


EPOCH_ROWS_PER_PAGE = 4


def _moon_window_half(emls):
    """Half width of the shown window: the widest moon window, at least 1.5 planet durations."""
    return max(emls.moon_window_half_width(), 1.5 * emls.planet_duration)


def epoch_rows(emls, derived):
    """One entry per planet epoch the planet stage fitted (rejected ones included), real (data) times.

    Each entry has the planet record (data, per-epoch planet model), and for the searched epochs the points of the
    moving search: the data after the planet model, the corrections and the wobble shift fitted with the best moon
    (shown), the moon model, and the planet part (the planet model with those corrections and that shift, minus 1).
    """
    records = getattr(emls, "report_planet_epochs", None) or []
    moving = getattr(emls, "report_moving", None)
    reasons = dict(_epoch_lists(emls))
    used = {round(float(t0), 6): i for i, t0 in enumerate(emls.bary_t0s)}
    precisions = getattr(emls, "ttv_precisions", None)
    rows = []
    for record in records:
        key = round(record["t0"], 6)
        index = used.get(key)
        row = {"record": record, "t0": record["t0"], "best_t0": record["best_t0"],
               "offset_minutes": (record["best_t0"] - record["t0"]) * 1440, "error_minutes": None,
               "reason": reasons.get(record["t0"]), "epoch": None, "moon": None}
        if index is not None:
            if precisions is not None and len(precisions) == len(emls.bary_t0s) and _finite(precisions[index]):
                row["error_minutes"] = float(precisions[index]) * 1440
            if index < len(derived["epochs"]):
                row["epoch"] = derived["epochs"][index]
        if index is not None and moving is not None and row["epoch"] is not None:
            points = moving["epoch_of"] == index
            if np.any(points):
                order = np.argsort(moving["time"][points])
                row["moon"] = {"time": moving["time"][points][order], "shown": moving["shown"][points][order],
                               "template": moving["model"][points][order],
                               "planet_part": moving["planet_part"][points][order]}
        rows.append(row)
    return rows


def _t0_lines(ax, row, scale):
    """Nominal (linear ephemeris) and fitted T0 of an epoch, x relative to the nominal T0 times scale."""
    ax.axvline(0, color='black', linestyle=':', linewidth=1.5, zorder=5, label="nominal T0 (linear ephemeris)")
    ax.axvline((row["best_t0"] - row["t0"]) * scale, color=PLANET_COLOR, linestyle='-.', linewidth=1.2, zorder=5,
               label="fitted T0 of this transit")


def _context(ax, row, emls, derived, scale):
    """Planet transit window, data gaps, edges and the moon mid-time of one epoch (x from the nominal T0)."""
    epoch, t0 = row["epoch"], row["t0"]
    half = _moon_window_half(emls)
    mid = (epoch["planet_mid"] + epoch["shift"] - t0) if epoch else (row["best_t0"] - t0)
    ax.axvspan((mid - emls.planet_duration / 2) * scale, (mid + emls.planet_duration / 2) * scale,
               color=PLANET_COLOR, alpha=0.13, linewidth=0)
    for before, after in derived.get("gaps") or []:
        a, b = before - t0, after - t0
        if b > -half and a < half:
            ax.axvspan(max(a, -half) * scale, min(b, half) * scale, facecolor='none', edgecolor=GAP_COLOR,
                       hatch='////', linewidth=0)
    curve = getattr(emls, "report_input_curve", None)
    if curve is not None and len(curve[0]):
        for edge in (np.min(curve[0]), np.max(curve[0])):
            if abs(edge - t0) < half:
                ax.axvline((edge - t0) * scale, color=GAP_COLOR, linewidth=1.5)
    if epoch and epoch.get("moon_t0_real") is not None:
        ax.axvline((epoch["moon_t0_real"] - t0) * scale, color=MODEL_COLOR, linestyle='--', linewidth=0.8)


def _data_model(ax, rax, x, data, model, bins, model_color, binned_model=False, xlabel=None, label=None):
    """Data, binned data and a model on ax; data minus model on rax. Arrays in relative flux, drawn in ppm."""
    data_ppm, model_ppm = _ppm(data), _ppm(model)
    order = np.argsort(x)
    ax.scatter(x, data_ppm, s=2.2, color=DATA_COLOR, alpha=0.6, linewidths=0, rasterized=True, zorder=1)
    _binned_overlay(ax, x, data_ppm, bins)
    if binned_model:
        centres, means, _ = binned(x, model_ppm, bins)
        ax.plot(centres, means, color=model_color, linewidth=1.4, label=label)
    else:
        ax.plot(*_broken_at_gaps(x[order], model_ppm[order]), color=model_color, linewidth=1.3, label=label)
    finite = data_ppm[np.isfinite(data_ppm)]
    if len(finite) > 10:
        low, high = np.percentile(finite, [1, 99])
        low, high = min(low, np.nanmin(model_ppm)), max(high, np.nanmax(model_ppm))
        span = max(high - low, 1e-9)
        ax.set_ylim(low - 0.12 * span, high + 0.12 * span)
    ax.tick_params(labelbottom=False)
    _style(ax)
    residual = data_ppm - model_ppm
    _residual_axis(rax, x, residual, bins, xlabel)
    rax.text(0.01, 0.95, f"RMS {np.nanstd(residual):.0f} ppm", transform=rax.transAxes, fontsize=5.5, va='top')


def _broken_at_gaps(x, y):
    """Insert NaN where consecutive x are more than 5 median spacings apart, so lines do not bridge data gaps."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3:
        return x, y
    steps = np.diff(x)
    breaks = np.flatnonzero(steps > 5 * np.median(steps[steps > 0])) + 1 if np.any(steps > 0) else []
    return np.insert(x, breaks, np.nan), np.insert(y, breaks, np.nan)


def _cell(fig, spec):
    cell = GridSpecFromSubplotSpec(2, 1, subplot_spec=spec, height_ratios=[2, 1], hspace=0.06)
    ax = fig.add_subplot(cell[0])
    rax = fig.add_subplot(cell[1], sharex=ax)
    return ax, rax


def _bins_for(x, width):
    """Number of bins of at least `width`, and of at least three point spacings so that bins hold points."""
    x = np.sort(np.asarray(x, dtype=float)[np.isfinite(x)])
    if len(x) < 2 or not width > 0:
        return 10
    steps = np.diff(x)
    spacing = np.median(steps[steps > 0]) if np.any(steps > 0) else 0.0
    return int(np.clip(np.ptp(x) / max(width, 3 * spacing), 8, 120))


def folded_page(emls, derived):
    """One row: the planet fold alone, the moon stacked alone, and both models on the same data."""
    fig = _page("folded transit: planet | moon | planet + moon", emls, derived)
    grid = GridSpec(1, 3, figure=fig, left=0.05, right=0.99, top=0.88, bottom=0.1, wspace=0.22)
    state = getattr(emls, "report_state", None) or {}
    moon_hours = 2 * state.get("half_moon_duration", 0.0) * 24
    panels = (_fold_planet_panel, _fold_moon_panel, _fold_combined_panel)
    for column, draw in enumerate(panels):
        ax, rax = _cell(fig, grid[0, column])
        try:
            draw(ax, rax, emls, derived, moon_hours)
            ax.set_title(textwrap.fill(ax.get_title().replace("\n", " "), 56))
        except Exception as error:
            _note_axis(ax, f"panel failed: {error}")
            rax.set_axis_off()
    fig.text(0.05, 0.015, textwrap.fill("Grey: points; black: binned means; green: planet model; vermillion: " + METHOD_NAME + " moving-moon "
             "model (moon; the planet shift of its wobble goes with the planet model); residual = data - model. "
             "Planet and combined panels are folded on the fitted planet "
             "mid-times, the moon panel on the selected moon mid-times; the green band is the planet transit (T14).",
             190), fontsize=6.5, color=MUTED)
    return [fig]


def _fold_planet_panel(ax, rax, emls, derived, moon_hours):
    fold_data = getattr(emls, "report_fold", None)
    if fold_data is None:
        _note_axis(ax, "No fold fit in this run.")
        rax.set_axis_off()
        return
    fold, best, start = fold_data["fold"], fold_data["params_best"], fold_data["start_params"]
    model = emls.transit_model(best, fold.time, fold.exposure).light_curve(best)
    start_model = emls.transit_model(start, fold.time, fold.exposure).light_curve(start)
    hours = fold.time * 24
    order = np.argsort(hours)
    ax.plot(hours[order], _ppm(start_model[order]), color=INJECTED_COLOR, linestyle='--', linewidth=0.9,
            label="input shape")
    _data_model(ax, rax, hours, fold.flux, model, _bins_for(hours, 0.25), PLANET_COLOR,
                xlabel="Hours from the planet mid-transit", label="fold fit")
    guess, theta = fold_data["guess"], fold_data["theta"]
    status = emls.fold_fit_status or {}
    ax.set_title(f"(a) Planet fold: T14 {guess[1] * 24:.2f}->{theta[1] * 24:.2f} h, b {guess[2]:.2f}->{theta[2]:.2f},"
                 f"\ndepth {guess[3] ** 2 * 1e6:.0f}->{theta[3] ** 2 * 1e6:.0f} ppm, "
                 f"{'converged' if status.get('converged') else 'NOT converged'}"
                 f"{', at bound ' + ', '.join(status['at_bound']) if status.get('at_bound') else ''}")
    ax.set_ylabel("Flux (ppm)")
    rax.set_ylabel("Residual")
    ax.legend(loc='lower left', fontsize=5.8)


def _fold_moon_panel(ax, rax, emls, derived, moon_hours):
    moving = getattr(emls, "report_moving", None)
    moon_t0s = list(getattr(emls, "recovered_t0s", None) or [])
    if moving is None or not any(t is not None for t in moon_t0s):
        _note_axis(ax, "No moon data.")
        rax.set_axis_off()
        return
    parts = [(moving["time"][moving["epoch_of"] == e] - t, moving["shown"][moving["epoch_of"] == e],
              moving["model"][moving["epoch_of"] == e]) for e, t in enumerate(moon_t0s) if t is not None]
    time = np.concatenate([p[0] for p in parts]) * 24
    flux = np.concatenate([p[1] for p in parts])
    model = np.concatenate([p[2] for p in parts])
    _data_model(ax, rax, time, flux, model, _bins_for(time, max(moon_hours / 4, 0.25)), MODEL_COLOR,
                binned_model=True, xlabel="Hours from the moon mid-transit", label="moving-moon model (binned)")
    ax.set_title(f"(b) Moon alone (planet and its corrections subtracted), {len(parts)} epochs at their moon "
                 f"mid-times:\nP_m {moving['period']:.3f} d, SNR {moving['snr']:.2f}, R {moving['radius']:.2f} R_earth, "
                 f"model depth {_fmt((derived['template_depth'] or np.nan) * 1e6, '.0f')} ppm")
    ax.set_ylabel("Flux (ppm)")
    rax.set_ylabel("Residual")


def _fold_combined_panel(ax, rax, emls, derived, moon_hours):
    rows = [row for row in epoch_rows(emls, derived) if row["moon"] is not None]
    if not rows:
        _note_axis(ax, "No searched epochs with moon data.")
        rax.set_axis_off()
        return
    xs, data, model = [], [], []
    for row in rows:
        moon, epoch = row["moon"], row["epoch"]
        planet_mid_real = epoch["planet_mid"] + epoch["shift"]
        xs.append((moon["time"] - planet_mid_real) * 24)
        data.append(moon["shown"] + moon["planet_part"])
        model.append(1 + moon["planet_part"] + (moon["template"] - 1))
    x, data, model = np.concatenate(xs), np.concatenate(data), np.concatenate(model)
    _data_model(ax, rax, x, data, model, _bins_for(x, 0.25), MODEL_COLOR, binned_model=True,
                xlabel="Hours from the fitted planet mid-transit", label="planet + moon (binned model)")
    ax.axvspan(-emls.planet_duration * 12, emls.planet_duration * 12, color=PLANET_COLOR, alpha=0.1, linewidth=0)
    ax.set_title(f"(c) Planet + moon on the same data: planet with the corrections fitted\nwith the best moon, plus the "
                 f"moving-moon model of each epoch (in transit {_fmt(derived.get('in_transit_fraction'), '.2f')})")
    ax.set_ylabel("Flux (ppm)")
    rax.set_ylabel("Residual")
    ax.legend(loc='lower left', fontsize=5.8)


def epoch_row_pages(emls, derived):
    """For every fitted epoch one row: planet alone | moon alone | planet + moon, each with its residuals."""
    rows = epoch_rows(emls, derived)
    if not rows:
        return []
    figures = []
    pages = int(np.ceil(len(rows) / EPOCH_ROWS_PER_PAGE))
    half = _moon_window_half(emls) if getattr(emls, "report_state", None) else 2 * emls.planet_duration
    for page in range(pages):
        chunk = rows[page * EPOCH_ROWS_PER_PAGE:(page + 1) * EPOCH_ROWS_PER_PAGE]
        fig = _page(f"single transits {page + 1}/{pages}: planet | moon | planet + moon", emls, derived)
        grid = GridSpec(max(len(chunk), 2), 3, figure=fig, left=0.05, right=0.99, top=0.9, bottom=0.07,
                        wspace=0.17, hspace=0.5, width_ratios=[0.8, 1, 1])
        for r, row in enumerate(chunk):
            for column, draw in enumerate((_epoch_planet_cell, _epoch_moon_cell, _epoch_combined_cell)):
                ax, rax = _cell(fig, grid[r, column])
                try:
                    draw(ax, rax, row, emls, derived, half)
                except Exception as error:
                    _note_axis(ax, f"panel failed: {error}")
                    rax.set_axis_off()
                if r == 0 and column == 0 and ax.axison:
                    handles = [h for h, label in zip(*ax.get_legend_handles_labels()) if "T0" in label]
                    if handles:
                        ax.legend(handles=handles, loc='lower left', fontsize=5.5, framealpha=0.9)
                if r < len(chunk) - 1:
                    rax.set_xlabel("")
                if row["reason"]:
                    for axis in (ax, rax):
                        if axis.axison:
                            axis.set_facecolor(REJECTED_FILL)
        fig.text(0.05, 0.008, textwrap.fill("Dotted black: nominal T0 (linear ephemeris); dash-dot green: fitted T0 "
                 "of the epoch; green band: planet transit (T14); dashed vermillion: selected moon mid-time; hatched: "
                 "data gap; thick grey: start/end of the data; pink background: epoch rejected by the planet stage. "
                 "Column (c) has the same residual as (b) by construction: data and model both add the planet part.",
                 200), fontsize=6.2, color=MUTED)
        figures.append(fig)
    skipped = [t0 for t0 in (getattr(emls, "input_t0s", None) or [])
               if all(abs(t0 - row["t0"]) > 1e-6 for row in rows)]
    if skipped and figures:
        figures[-1].text(0.05, 0.04, textwrap.shorten(
            f"{len(skipped)} epochs in the span skipped before the fit (fewer than {emls.min_cadences_per_t0} points "
            f"within two durations): " + ", ".join(f"{t:.1f}" for t in skipped), 230, placeholder="..."),
            fontsize=6.2, color=MUTED)
    return figures


def _offset_text(row):
    error = f" +- {row['error_minutes']:.1f}" if row["error_minutes"] is not None else ""
    return f"fitted - nominal T0 {row['offset_minutes']:+.1f}{error} min"


def _epoch_extent(row, half):
    """Half width (h) of the x axis of every panel of an epoch row, so the planet, moon and combined panels share it:
    the moon window, widened to the planet data and the fitted T0 when they reach further. Centred on the nominal T0,
    so the fitted T0 shows as a shift from the middle of the panel."""
    hours = (row["record"]["time"] - row["t0"]) * 24
    planet = np.nanmax(np.abs(hours)) if len(hours) else 0.0
    return max(half * 24, planet, abs(row["offset_minutes"]) / 60 * 1.2, 1e-3)


def _epoch_planet_cell(ax, rax, row, emls, derived, half):
    record = row["record"]
    _t0_lines(ax, row, 24)
    _t0_lines(rax, row, 24)
    if row["moon"] is not None:
        # The whole moon window, as the moon and combined panels, with the planet fitted to this transit alone (the
        # planet stage; flat outside the points it was fitted on) and its residuals; dashed, the planet as the joint
        # fit with the best moon leaves it (its corrections and wobble shift), so a depth the moon takes shows.
        moon = row["moon"]
        hours = (moon["time"] - row["t0"]) * 24
        order = np.argsort(record["time"])
        fitted = np.interp(moon["time"], np.asarray(record["time"])[order], np.asarray(record["model"])[order],
                           left=1.0, right=1.0)
        _data_model(ax, rax, hours, moon["shown"] + moon["planet_part"], fitted, _bins_for(hours, 0.5), PLANET_COLOR,
                    xlabel="h from nominal T0")
        ax.plot(*_broken_at_gaps(hours, _ppm(1 + moon["planet_part"])), color=MODEL_COLOR, linewidth=1.0,
                linestyle="--", label="planet in the joint fit with the moon")
    else:
        hours = (record["time"] - row["t0"]) * 24
        _data_model(ax, rax, hours, record["flux"], record["model"], _bins_for(hours, 0.5), PLANET_COLOR,
                    xlabel="h from nominal T0")
    extent = _epoch_extent(row, half)
    ax.set_xlim(-extent, extent)
    title = f"T0 {row['t0']:.3f}: {_offset_text(row)}"
    if row["reason"]:
        title += f"\nREJECTED: {row['reason']}"
    else:
        notes = [f"RMS ratio {e['rms_ratio']:.1f}" for e in getattr(emls, "epochs_flagged_rms", []) or []
                 if abs(e["t0"] - row["t0"]) < 1e-6]
        notes += ["rp at bound" for e in getattr(emls, "epochs_flagged_rp", []) or [] if abs(e["t0"] - row["t0"]) < 1e-6]
        title += "\n(a) planet alone" + ("; dashed: planet in the joint fit with the moon" if row["moon"] is not None else "") \
            + (f"; flagged: {', '.join(notes)}" if notes else "")
    ax.set_title(title, fontsize=6.6, color=MODEL_COLOR if row["reason"] else INK)
    ax.set_ylabel("ppm", fontsize=6)


def _epoch_moon_cell(ax, rax, row, emls, derived, half):
    if row["moon"] is None:
        _note_axis(ax, "Not searched: " + (f"rejected ({row['reason']})" if row["reason"] else "no moon window"))
        rax.set_axis_off()
        return
    moon, epoch = row["moon"], row["epoch"]
    x = (moon["time"] - row["t0"]) * 24
    for axis in (ax, rax):
        _context(axis, row, emls, derived, 24)
        _t0_lines(axis, row, 24)
    moon_hours = 2 * emls.report_state["half_moon_duration"] * 24
    _data_model(ax, rax, x, moon["shown"], moon["template"], _bins_for(x, max(moon_hours / 4, 0.5)),
                MODEL_COLOR, xlabel="h from nominal T0")
    ax.set_xlim(-_epoch_extent(row, half), _epoch_extent(row, half))
    title = (f"(b) moon alone: SNR {_fmt(epoch.get('snr'), '.1f')}, without it {_fmt(epoch.get('loo_snr'), '.1f')}, "
             f"in transit {_fmt(epoch.get('in_transit_fraction'), '.2f')}\nedge {_fmt(epoch.get('edge'), '.2f')} d")
    if epoch.get("edge_kind"):
        title += f" ({epoch['edge_kind']})"
    if epoch.get("near_edge") and epoch.get("step") is not None:
        title += f", step {epoch['step'] * 1e6:+.0f} ppm"
    ax.set_title(title, fontsize=6.6, color=MODEL_COLOR if epoch.get("near_edge") else INK)


def _epoch_combined_cell(ax, rax, row, emls, derived, half):
    if row["moon"] is None:
        _note_axis(ax, "No combined model: the epoch was not searched.")
        rax.set_axis_off()
        return
    moon = row["moon"]
    x = (moon["time"] - row["t0"]) * 24
    for axis in (ax, rax):
        _context(axis, row, emls, derived, 24)
        _t0_lines(axis, row, 24)
    data = moon["shown"] + moon["planet_part"]
    model = 1 + moon["planet_part"] + (moon["template"] - 1)
    _data_model(ax, rax, x, data, model, _bins_for(x, 1.0), MODEL_COLOR, xlabel="h from nominal T0")
    ax.set_xlim(-_epoch_extent(row, half), _epoch_extent(row, half))
    shifts = {round(s["t0"], 6): s["shift_minutes"] for s in getattr(emls, "planet_t0_shifts", None) or []}
    shift = shifts.get(round(row["t0"], 6))
    ax.set_title("(c) planet (with the best-moon corrections) + moon" +
                 (f"\nmid-time shift fitted with the moon {shift:+.1f} min" if shift is not None else ""), fontsize=6.6)


def timing_noise_page(emls, derived):
    """TTV analysis (O-C, periodogram, per-epoch signal) and the red-noise measurement."""
    fig = _page("timing and noise", emls, derived)
    grid = GridSpec(2, 3, figure=fig, left=0.06, right=0.985, top=0.9, bottom=0.08, wspace=0.25, hspace=0.42)
    for spec, draw in ((grid[0, 0:2], _timing_panel), (grid[0, 2], _ttv_periodogram_panel)):
        ax = fig.add_subplot(spec)
        try:
            draw(ax, emls)
        except Exception as error:
            _note_axis(ax, f"panel failed: {error}")
    ax = fig.add_subplot(grid[1, 0])
    try:
        _epoch_snr_panel(ax, emls, derived)
    except Exception as error:
        _note_axis(ax, f"panel failed: {error}")
    axes = (fig.add_subplot(grid[1, 1]), fig.add_subplot(grid[1, 2]))
    try:
        _red_noise_panels(axes, emls)
    except Exception as error:
        for ax in axes:
            _note_axis(ax, f"panel failed: {error}")
    return [fig]


def _ttv_periodogram_panel(ax, emls):
    data = getattr(emls, "report_ttv_periodogram", None)
    if data is None:
        _note_axis(ax, f"No TTV periodogram: {METHOD_NAME} computes it with more than 5 epochs.")
        return
    periods, power = data
    ax.plot(periods, power, color=REFERENCE_COLOR, linewidth=0.8)
    best = int(np.argmax(power))
    ax.axvline(periods[best], color=MODEL_COLOR, linestyle='--', linewidth=0.8, label=f"peak {periods[best]:.1f} d")
    ax.set_xscale('log')
    ax.set_xlabel("Period (d)")
    ax.set_ylabel("Lomb-Scargle power")
    ax.set_title("Periodogram of the fitted epoch times")
    ax.legend(loc='upper right', fontsize=5.8)
    _style(ax)


def red_noise_curve(time, flux, exclusion_mask, widths):
    """RMS of the means of consecutive full bins of each width, over the unbinned RMS, and the mean points per bin.

    The same selection as `measure_red_noise` is passed in as exclusion_mask (True = kept). Unweighted, for the figure.
    """
    time, flux = np.asarray(time, dtype=float)[exclusion_mask], np.asarray(flux, dtype=float)[exclusion_mask]
    sigma = np.std(flux)
    ratios, counts = [], []
    for width in widths:
        index = np.floor((time - time[0]) / width).astype(int)
        _, start, number = np.unique(index, return_index=True, return_counts=True)
        means = np.add.reduceat(flux, start) / number
        full = number >= max(2, 0.5 * np.median(number))
        if np.sum(full) < 10 or not sigma > 0:
            ratios.append(np.nan)
            counts.append(np.nan)
            continue
        ratios.append(float(np.std(means[full]) / sigma))
        counts.append(float(np.mean(number[full])))
    return np.array(ratios), np.array(counts)


def _red_noise_panels(axes, emls):
    data = getattr(emls, "report_red_noise", None)
    if data is None:
        for ax in axes:
            _note_axis(ax, "Red noise not measured in this run.")
        return
    order = np.argsort(data["time"])
    time, flux = np.asarray(data["time"], dtype=float)[order], np.asarray(data["flux"], dtype=float)[order]
    flux_err = None if data["flux_err"] is None else np.asarray(data["flux_err"], dtype=float)[order]
    # The points measure_red_noise keeps: away from every planet epoch by more than the widest moon window.
    epochs = emls.planet_t0 + emls.planet_period * np.arange(
        np.floor((time[0] - emls.planet_t0) / emls.planet_period) - 1,
        np.ceil((time[-1] - emls.planet_t0) / emls.planet_period) + 2)
    keep = np.isfinite(flux)
    for epoch in epochs:
        keep &= np.abs(time - epoch) >= data["exclusion"]
    cadence = float(np.median(np.diff(time[keep]))) if np.sum(keep) > 2 else np.nan
    if not np.isfinite(cadence) or np.sum(keep) < 50:
        for ax in axes:
            _note_axis(ax, "Too few points away from the epochs for the red-noise figure.")
        return
    widths = np.unique(np.geomspace(cadence, max(data["bin_width"] * 4, cadence * 10), 14))
    ratios, counts = red_noise_curve(time, flux, keep, widths)
    ax = axes[0]
    good = np.isfinite(ratios)
    ax.loglog(widths[good] * 24, ratios[good], 'o-', color=BIN_COLOR, markersize=3, label="binned RMS / unbinned RMS")
    ax.loglog(widths[good] * 24, 1 / np.sqrt(counts[good]), color=NOISE_COLOR, linestyle='-.',
              label="white noise 1/sqrt(N), N = mean points per bin")
    ax.axvline(data["bin_width"] * 24, color=MODEL_COLOR, linestyle='--', linewidth=0.9,
               label=f"moon duration ({data['bin_width'] * 24:.1f} h)")
    ax.set_xlabel("Bin width (h)")
    ax.set_ylabel("Relative RMS")
    ax.set_title("Out-of-epoch scatter against bin size (unweighted)")
    ax.legend(loc='lower left', fontsize=5.8)
    _style(ax)
    ax = axes[1]
    betas = []
    for width in widths:
        try:
            betas.append(emls.measure_red_noise(time, flux, data["exclusion"], width, flux_err))
        except Exception:
            betas.append(None)
    betas = np.array([np.nan if b is None else b for b in betas], dtype=float)
    ax.semilogx(widths * 24, betas, 'o-', color=BIN_COLOR, markersize=3, label="beta at this bin width")
    ax.axhline(1, color=NOISE_COLOR, linestyle='-.', label="white noise")
    ax.axvline(data["bin_width"] * 24, color=MODEL_COLOR, linestyle='--', linewidth=0.9, label="moon duration")
    ax.scatter([data["bin_width"] * 24], [emls.red_noise_measured if _finite(emls.red_noise_measured) else np.nan],
               s=40, color=MODEL_COLOR, zorder=5,
               label=f"beta used {emls.red_noise_factor:.2f} (measured {_fmt(emls.red_noise_measured, '.2f')})")
    ax.set_xlabel("Bin width (h)")
    ax.set_ylabel("beta (Pont et al. 2006)")
    ax.set_title(f"Red-noise factor (adjacent-bin differences, as {METHOD_NAME})")
    ax.legend(loc='upper left', fontsize=5.8)
    _style(ax)


def moon_parameters_page(emls, derived):
    """The best moon hypothesis explained with the run's own values (`parameter_figure`), under the report header."""
    fig = _page("moon parameters", emls, derived)
    return [moon_parameters_figure(moon_parameter_values(emls), fig=fig, header=False)]


SECTIONS = (("summary", summary_page), ("moon parameters", moon_parameters_page), ("folded transit", folded_page),
            ("timing and noise", timing_noise_page),
            ("single transits", epoch_row_pages))


def _failure_page(title, error, emls=None):
    """A page with a short note in place of a section that failed."""
    fig = Figure(figsize=PAGE_SIZE)
    fig.text(0.05, 0.6, f"Section '{title}' failed: {type(error).__name__}: {str(error)[:300]}", fontsize=10,
             color=INK, wrap=True)
    fig.text(0.05, 0.5, "The traceback is in the run log; the other sections are not affected.", fontsize=8,
             color=MUTED)
    return fig


def _write_flags(emls, derived, path):
    """Write the flag rows and the decision next to the PDF, for tables across targets; failures are only logged."""
    try:
        content = {"decision": derived.get("decision"), "max_snr": getattr(emls, "max_snr", None),
                   "detection_snr": detection_snr(emls), "fap_combined": getattr(emls, "fap_combined", None),
                   "fap": getattr(emls, "fap", None), "fap_upper": getattr(emls, "fap_upper", None),
                   "in_transit_fraction": derived.get("in_transit_fraction"),
                   "planet_fit_alert": planet_fit_alert(emls),
                   "flags": compute_flags(emls, derived)}
        with open(path, "w") as file:
            json.dump(content, file, indent=1, default=str)
    except Exception:
        logging.exception(METHOD_NAME + " report: the flags file could not be written")


def write_report(emls, path=None, sections=None):
    """Write the vetting report of a finished run and return its path.

    Each section runs in its own guard: a failing one is replaced by a short note and logged. The PDF is
    written to ``<path>.partial`` and moved into place at the end, so a failure never leaves a truncated
    report nor replaces a good one. Raises only if the PDF itself cannot be written; use
    `write_report_safely` (or `ExoMoonLeastSquares.write_report`) in a run.
    """
    path = path or os.path.join(emls.object_dir, REPORT_NAME)
    sections = SECTIONS if sections is None else sections
    partial = path + ".partial"
    try:
        derived = derive(emls)
    except Exception as error:
        logging.exception(METHOD_NAME + " report: the vetting quantities could not be measured")
        derived = {"epochs": [], "decision": None, "empirical": (None, 0, None, None), "gaps": [],
                   "in_transit_fraction": None, "moon_depth": None, "template_depth": None, "planet_depth": None,
                   "error": str(error)}
    emls.report_derived = derived
    try:
        alert = planet_fit_alert(emls)
    except Exception:
        logging.exception(METHOD_NAME + " report: the planet-fit alert could not be computed")
        alert = None
    try:
        with rc_context(REPORT_RC), PdfPages(partial) as pdf:
            for title, section in sections:
                try:
                    figures = section(emls, derived)
                except Exception as error:
                    logging.exception(METHOD_NAME + " report: section %s failed and was replaced by a note", title)
                    try:
                        figures = [_failure_page(title, error)]
                    except Exception:
                        figures = []
                for figure in figures:
                    try:
                        if alert:
                            try:
                                _add_alert(figure, alert)
                            except Exception:
                                logging.exception(METHOD_NAME + " report: the planet-fit banner could not be drawn")
                        pdf.savefig(figure)
                    except Exception as error:
                        logging.exception(METHOD_NAME + " report: a page of section %s could not be saved", title)
                        pdf.savefig(_failure_page(title, error))
            info = pdf.infodict()
            info['Title'] = f"{METHOD_NAME} vetting report {os.path.basename(os.path.normpath(emls.object_dir or ''))}"
        os.replace(partial, path)
        _write_flags(emls, derived, os.path.splitext(path)[0] + "_flags.json")
    finally:
        if os.path.exists(partial):
            try:
                os.remove(partial)
            except OSError:
                pass
    logging.info("%s report written to %s", METHOD_NAME, path)
    return path


def write_report_safely(emls, path=None):
    """Write the report and never raise: a problem in the report must not stop a search."""
    try:
        return write_report(emls, path)
    except (Exception, SystemExit):  # some libraries exit instead of raising; KeyboardInterrupt still goes through
        try:
            logging.exception("The %s report could not be written", METHOD_NAME)
        except Exception:
            pass
        return None


# ======================================================================================================================
# Reports of existing runs
# ======================================================================================================================

def load_null_snrs(result_path):
    """Return the stored null SNRs of a run: the null_snrs of an emls_results.json or of a driver result.json."""
    with open(result_path) as file:
        data = json.load(file)
    nulls = data.get("null_snrs")
    if not nulls:
        raise ValueError(f"{result_path} holds no null_snrs")
    return [float(value) for value in nulls if value is not None]


def compare_with_stored(emls, result_path, keys=("max_snr", "fap", "fap_upper", "fap_empirical")):
    """Return {key: (stored, reproduced, equal)} for the search results of a stored run."""
    with open(result_path) as file:
        stored = json.load(file)
    comparison = {}
    for key in keys:
        old, new = stored.get(key), getattr(emls, key, None)
        equal = (old is None and new is None) or (_finite(old) and _finite(new) and
                                                  np.isclose(float(old), float(new), rtol=1e-9, atol=0))
        comparison[key] = (old, new, bool(equal))
    return comparison


def build_report_from_run(emls, result_path=None, null_snrs=None, inject_params=None, path=None):
    """Repeat the search of an existing target with its stored nulls and write its report.

    The nulls are not searched again: ``run(null_snrs=...)`` takes them as they are, so the false-alarm
    probabilities equal the stored ones whenever the search itself is unchanged; the comparison returned
    says whether they do. emls is built with the same inputs as the stored run (null_runs may be 0).

    Parameters
    ----------
    emls : ExoMoonLeastSquares
        The search, not run yet.
    result_path : str, optional
        emls_results.json or driver result.json of the stored run; its null_snrs are used when null_snrs
        is not given, and its max_snr, fap, fap_upper and fap_empirical are compared.
    null_snrs : list of float, optional
        Null SNRs to use instead of those of result_path.

    Returns
    -------
    tuple
        (report path or None, comparison dict or None).
    """
    if null_snrs is None and result_path is not None:
        null_snrs = load_null_snrs(result_path)
    emls.run(plot=True, inject_params=inject_params, null_snrs=null_snrs, report=path is None)
    report_path = emls.report_path if path is None else write_report_safely(emls, path)
    comparison = compare_with_stored(emls, result_path) if result_path is not None else None
    if comparison:
        for key, (old, new, equal) in comparison.items():
            logging.log(logging.INFO if equal else logging.WARNING, "Stored %s %s, reproduced %s%s", key, old, new,
                        "" if equal else ": DIFFERENT")
    return report_path, comparison
