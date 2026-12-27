"""One-page explanation of the moon parameters an EMLS run reports, drawn with the run's own values.

`moon_parameter_values` gathers from a finished `ExoMoonLeastSquares` run a plain dictionary (stored as
``moon_parameters`` in ``emls_results.json``); `moon_parameters_figure` draws the page from that dictionary
alone, so the figure can be redrawn from a results file with `plot_moon_parameters` without running EMLS.

The six panels:

1. best_period and best_alpha: the moon orbit seen from above the orbital plane, alpha being the moon phase at
   the planet reference transit (x = -a_m cos(phase) along the planet motion), a_m = best_tau * v_p;
2. best_tau: the sky view, best_tau = a_m / v_p, the largest moon-planet transit time offset;
3. best_radius: a schematic transit of one epoch, planet plus moon, the moon depth (R_moon / R_star)^2;
4. the moon offset of every used epoch (the moon mid-time of the moving-moon model), inside +-best_tau;
5. alias_family: the periods with nearly the same SNR, 1 / P_alias = 1 / P_moon + k / P_planet;
6. tidal_survival: the largest moons that survive tides on a prograde and on a retrograde orbit, with best_radius.

The page is part of the vetting report (`report.SECTIONS`), where it is drawn in its own guard like every page.
"""
import json
import logging
import textwrap

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, FancyArrowPatch

from sherlockpipe.exomoon.constants import R_earth_to_R_sun

PAGE_SIZE = (11.69, 8.27)  # A4 landscape, inches, as the report
INK = '#1f2933'
MUTED = '#6b7785'
STAR_COLOR = '#f2c14e'
PLANET_COLOR = '#2f5d8a'
MOON_COLOR = '#c8553d'
ALIAS_COLOR = '#7a8f3a'
BAND_ALPHA = 0.08
ALIASES_SHOWN = 10
ALIASES_LABELLED = 4  # the best and the next strongest members get a label, the rest only a stem
SUBTITLE_WIDTH = 60  # characters per subtitle line


def _float(value):
    """Return value as a float, or None when it is missing or not finite."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def moon_parameter_values(emls):
    """Return the values the moon-parameter page needs, as a JSON-ready dict, from a finished run.

    Parameters
    ----------
    emls : ExoMoonLeastSquares
        A search after `run` (or `search_run`).

    Returns
    -------
    dict
        Planet: period, duration (d), depth ((Rp/R*)^2), star_radius (R_sun), speed (R_sun/d). Moon: period,
        alpha (rad), tau (d), semimajor_axis (R_sun, tau * speed), radius (R_earth), depth, half_duration (d).
        epochs (number of each used epoch from the first), offsets (d, the moon mid-time of the moving-moon model
        in each epoch from the planet mid-time, NaN where the moon does not cross the star in the data),
        aliases (list of {k, mirror, period, snr}), tidal (largest surviving radius, prograde and retrograde,
        R_earth), max_snr, moon_motion.
    """
    planet_period = float(emls.planet_period)
    star_radius = float(emls.star_radius)
    speed = float(emls.planet_speed())
    tau = _float(getattr(emls, "best_tau", None))
    period = _float(getattr(emls, "recovered_period", None))
    alpha = _float(getattr(emls, "recovered_alpha", None))
    radius = _float(getattr(emls, "best_snr_radius", None))
    rp = _float(getattr(emls, "planet_rp_over_rstar", None))
    if rp is None:
        rp = float(emls.planet_radius) * R_earth_to_R_sun / star_radius
    half_duration = float(emls.planet_duration) / 2
    if period is not None:
        half_duration = float(emls.search_input(period, 0.0, emls.planet_mass, period,
                                                emls.planet_impact_param).half_moon_transit_duration)
    t0s = np.asarray(emls.moving_centres(), dtype=float) if len(emls.bary_t0s) else np.zeros(0)
    epochs = np.rint((t0s - t0s[0]) / planet_period).astype(int).tolist() if len(t0s) else []
    offsets = None
    moon_t0s = list(getattr(emls, "recovered_t0s", None) or [])
    if len(moon_t0s) == len(t0s) and len(t0s):
        # the moon mid-time of the moving-moon model in each epoch (deepest point), from the planet mid-time
        offsets = [float("nan") if moon_t0 is None else float(moon_t0 - t0) for moon_t0, t0 in zip(moon_t0s, t0s)]
    aliases = [{"k": int(a["k"]), "mirror": bool(a.get("mirror", False)), "period": float(a["period"]),
                "snr": _float(a.get("snr"))} for a in (getattr(emls, "aliases", None) or [])[:ALIASES_SHOWN]]
    return {
        "planet": {"period": planet_period, "duration": float(emls.planet_duration), "depth": rp ** 2,
                   "star_radius": star_radius, "speed": speed},
        "moon": {"period": period, "alpha": alpha, "tau": tau,
                 "semimajor_axis": None if tau is None else tau * speed, "radius": radius,
                 "depth": None if radius is None else (radius * R_earth_to_R_sun / star_radius) ** 2,
                 "half_duration": half_duration},
        "epochs": epochs, "offsets": offsets, "aliases": aliases,
        "tidal": {"prograde": _float(getattr(emls, "max_surviving_moon_radius", None)),
                  "retrograde": _float(getattr(emls, "max_surviving_moon_radius_retrograde", None))},
        "max_snr": _float(getattr(emls, "max_snr", None)),
        "moon_motion": True,
    }


def _clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _title(ax, title, subtitle):
    """Bold panel title with a two-line grey subtitle holding the formula and the values."""
    lines = "\n".join(textwrap.fill(line, SUBTITLE_WIDTH) for line in subtitle.split("\n"))
    ax.set_title(lines, loc="left", color=MUTED, fontsize=6.8, pad=4)
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, 12 + 9 * (lines.count("\n") + 1)),
                textcoords="offset points",
                color=INK, fontsize=9, fontweight="bold", va="bottom")


def _missing(ax, text):
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", color=MUTED, fontsize=8, transform=ax.transAxes)


def _orbit_panel(ax, values):
    moon = values["moon"]
    ax.set_aspect("equal")
    ax.axis("off")
    alpha = moon["alpha"]
    ax.add_patch(Circle((0, 0), 1, fill=False, ec=MOON_COLOR, lw=0.9, ls=(0, (3, 3))))
    ax.add_patch(Circle((0, 0), 0.13, color=PLANET_COLOR, zorder=3))
    mx, my = -np.cos(alpha), np.sin(alpha)
    ax.add_patch(Circle((mx, my), 0.07, color=MOON_COLOR, zorder=3))
    ax.plot([0, -1.25], [0, 0], color=MUTED, lw=0.7)
    ax.plot([0, mx], [0, my], color=MOON_COLOR, lw=0.9)
    start = 180 - np.degrees(alpha % (2 * np.pi))
    ax.add_patch(Arc((0, 0), 0.7, 0.7, theta1=min(start, 180), theta2=max(start, 180), color=INK, lw=0.9))
    middle = np.radians(180 - np.degrees(alpha % (2 * np.pi)) / 2)
    ax.text(0.5 * np.cos(middle), 0.5 * np.sin(middle), "α", fontsize=10, color=INK, ha="center", va="center")
    ax.text(mx / 2 + 0.1, my / 2 + 0.06, "a$_{moon}$", color=MOON_COLOR, fontsize=8)
    ax.add_patch(FancyArrowPatch((0.75, 0.75), (1.0, 0.2), connectionstyle="arc3,rad=-0.25", arrowstyle="-|>",
                                 mutation_scale=10, color=MOON_COLOR))
    ax.text(1.05, 0.55, "one orbit\n= best_period", color=MOON_COLOR, fontsize=7.5)
    ax.add_patch(FancyArrowPatch((0.2, -1.5), (0.9, -1.5), arrowstyle="-|>", mutation_scale=10, color=PLANET_COLOR))
    ax.text(1.0, -1.55, "planet motion", color=PLANET_COLOR, fontsize=7.5)
    ax.annotate("", xy=(0, -1.2), xytext=(0, -1.85), arrowprops=dict(arrowstyle="-|>", color=MUTED))
    ax.text(0.07, -1.9, "to the observer", color=MUTED, fontsize=7, va="top")
    ax.set_xlim(-1.6, 2.1)
    ax.set_ylim(-2.2, 1.3)
    _title(ax, "1. best_period, best_alpha: the moon orbit",
           "best_period = %.4g d, best_alpha = α = %.2f rad (phase at the reference transit)\n"
           "a$_{moon}$ = best_tau × v$_{planet}$ = %.3g R$_\\odot$; orbit seen from above, not to scale"
           % (moon["period"], alpha, moon["semimajor_axis"]))


def _sky_panel(ax, values):
    moon, planet = values["moon"], values["planet"]
    ax.set_aspect("equal")
    ax.axis("off")
    a_star = moon["semimajor_axis"] / planet["star_radius"]
    # The orbit is drawn at its true size relative to the star, but at least visible and at most 3 stellar radii.
    a_draw = float(np.clip(a_star, 0.35, 3.0))
    ax.add_patch(Circle((0, 0), 1, color=STAR_COLOR))
    ax.add_patch(Circle((0, 0), 0.11, color=PLANET_COLOR, zorder=3))
    xm = -a_draw * np.cos(moon["alpha"])
    ax.add_patch(Circle((xm, 0), 0.06, color=MOON_COLOR, zorder=3))
    ax.plot([-a_draw, a_draw], [0, 0], color=MUTED, lw=0.7, ls=(0, (3, 3)))
    ax.annotate("", xy=(xm, 0.3), xytext=(0, 0.3), arrowprops=dict(arrowstyle="<->", color=MOON_COLOR))
    ax.text(xm / 2, 0.4, "a$_{moon}$ cos(phase)", ha="center", color=MOON_COLOR, fontsize=7.5)
    ax.add_patch(FancyArrowPatch((0.3, -1.3), (1.0, -1.3), arrowstyle="-|>", mutation_scale=10, color=PLANET_COLOR))
    ax.text(1.05, -1.3, "v$_{planet}$ = %.3g R$_\\odot$/d\n(from T14 and b)" % planet["speed"], color=PLANET_COLOR,
            fontsize=7.5, va="center")
    lim = max(1.5, a_draw + 0.3)
    ax.set_xlim(-lim, lim + 0.6)
    ax.set_ylim(-1.7, 1.2)
    scale = "" if a_draw == a_star else " (orbit drawn at %.2f R$_*$, true %.3g R$_*$)" % (a_draw, a_star)
    _title(ax, "2. best_tau: the moon distance as a time",
           "best_tau = a$_{moon}$ / v$_{planet}$ = %.3g / %.3g = %.4g d = %.3g h\n"
           "moon transit offset = best_tau × cos(phase) in each epoch%s"
           % (moon["semimajor_axis"], planet["speed"], moon["tau"], moon["tau"] * 24, scale))


def _trapezoid(t, centre, duration, depth, ingress):
    return depth * np.clip((duration / 2 - np.abs(t - centre)) / max(ingress, 1e-9), 0, 1)


def _transit_panel(ax, values):
    moon, planet = values["moon"], values["planet"]
    offsets = values.get("offsets") or []
    index = int(np.nanargmax(np.abs(offsets))) if offsets and np.any(np.isfinite(offsets)) else None
    offset = offsets[index] * 24 if index is not None else moon["tau"] * 24 * np.cos(moon["alpha"])
    epoch = values["epochs"][index] if index is not None and index < len(values["epochs"]) else None
    duration_p = planet["duration"] * 24
    duration_m = 2 * moon["half_duration"] * 24
    span = max(duration_p, abs(offset) + duration_m) * 1.25
    t = np.linspace(-span, span, 3000)
    ingress_p = duration_p * np.sqrt(planet["depth"]) / (1 + np.sqrt(planet["depth"]))
    planet_dip = _trapezoid(t, 0, duration_p, planet["depth"] * 1e6, max(ingress_p, 0.02 * duration_p))
    moon_dip = _trapezoid(t, offset, duration_m, (moon["depth"] or 0) * 1e6, 0.05 * duration_m)
    ax.plot(t, -planet_dip, color=PLANET_COLOR, lw=0.9, ls=":", label="planet alone")
    ax.plot(t, -(planet_dip + moon_dip), color=INK, lw=1.3, label="planet + moon")
    ax.fill_between(t, -planet_dip, -(planet_dip + moon_dip), color=MOON_COLOR, alpha=0.35, lw=0, label="moon")
    ax.axvspan(-moon["tau"] * 24, moon["tau"] * 24, color=MOON_COLOR, alpha=BAND_ALPHA, lw=0)
    x = offset + duration_m / 2 + 0.03 * span
    ax.annotate("", xy=(x, -(moon["depth"] or 0) * 1e6), xytext=(x, 0),
                arrowprops=dict(arrowstyle="<->", color=MOON_COLOR))
    ax.text(x + 0.02 * span, -(moon["depth"] or 0) * 0.5e6, "%.3g ppm" % ((moon["depth"] or 0) * 1e6),
            color=MOON_COLOR, va="center", fontsize=7.5)
    ax.set_xlabel("hours from the planet mid-transit")
    ax.set_ylabel("flux (ppm)")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    _clean(ax)
    where = "epoch %d, the largest offset" % epoch if epoch is not None else "phase alpha"
    _title(ax, "3. best_radius: from the moon transit depth",
           "depth = (R$_{moon}$ / R$_*$)$^2$ → best_radius = %.3g R$_\\oplus$ (R$_*$ = %.3g R$_\\odot$)\n"
           "schematic transit of %s: moon %.2g h from the planet; band = ±best_tau"
           % (moon["radius"], planet["star_radius"], where, offset))


def _epochs_panel(ax, values):
    moon = values["moon"]
    offsets = values.get("offsets")
    if not offsets:
        _missing(ax, "no epoch offsets")
        return
    epochs = np.asarray(values["epochs"][:len(offsets)])
    hours = np.asarray(offsets) * 24
    tau_h = moon["tau"] * 24
    ax.axhspan(-tau_h, tau_h, color=MOON_COLOR, alpha=BAND_ALPHA, lw=0)
    ax.axhline(0, color=PLANET_COLOR, lw=0.8, ls=":")
    ax.plot(epochs, hours, "o", color=MOON_COLOR, ms=5, mec="white", mew=1)
    ax.set_ylim(-1.25 * tau_h, 1.25 * tau_h)
    for sign, label in ((1, "+best_tau"), (-1, "−best_tau")):
        ax.text(0.995, sign * tau_h, label, transform=ax.get_yaxis_transform(), color=MOON_COLOR, fontsize=7,
                ha="right", va="bottom" if sign > 0 else "top")
    ax.set_xlabel("planet epoch (from the first used transit)")
    ax.set_ylabel("moon offset (h)")
    _clean(ax)
    model = "the moon keeps moving during the offset" if values.get("moon_motion") else "frozen phase"
    _title(ax, "4. What MYCROFT fits: one moon offset per transit",
           "phase in epoch e = α + 2π (e P$_{planet}$ mod P$_{moon}$) / P$_{moon}$; offset ≈ best_tau cos(phase)\n"
           "best (period, α) of the grid, %d used epochs (%s)" % (len(offsets), model))


def _alias_panel(ax, values):
    moon, planet = values["moon"], values["planet"]
    aliases = [a for a in values.get("aliases") or [] if a.get("snr") is not None]
    if not aliases:
        _missing(ax, "no alias family")
        return
    # Labels for the best member and the strongest others, skipping one that would overlap a label already placed.
    spread = max(a["period"] for a in aliases) - min(a["period"] for a in aliases) or 1.0
    labelled = []
    for a in sorted(aliases, key=lambda a: (not (a["k"] == 0 and not a["mirror"]), -a["snr"])):
        if len(labelled) < ALIASES_LABELLED and all(abs(a["period"] - b["period"]) > 0.08 * spread for b in labelled):
            labelled.append(a)
    for a in aliases:
        best = a["k"] == 0 and not a["mirror"]
        color = MOON_COLOR if best else ALIAS_COLOR
        ax.vlines(a["period"], 0, a["snr"], color=color, lw=1.4 if best else 1.0)
        ax.plot(a["period"], a["snr"], "o", color=color, ms=4.5)
        label = "best" if best else ("k=%+d%s" % (a["k"], " m" if a["mirror"] else ""))
        if best or a in labelled:
            ax.text(a["period"], a["snr"] * 1.02 + 0.1, "%s\n%.4g d" % (label, a["period"]), ha="center",
                    va="bottom", color=color, fontsize=6.3)
    ax.set_ylim(0, max(a["snr"] for a in aliases) * 1.3)
    ax.set_xlabel("moon period (d)")
    ax.set_ylabel("SNR")
    _clean(ax)
    _title(ax, "5. alias_family: periods that fit almost as well",
           "one moon position per transit: 1 / P$_{alias}$ = 1 / P$_{moon}$ + k / P$_{planet}$ (m: mirror alias)\n"
           "best %.4g d, P$_{planet}$ = %.4g d; %d members with their SNR, the strongest labelled"
           % (moon["period"], planet["period"], len(aliases)))


def _tidal_panel(ax, values):
    moon, tidal = values["moon"], values.get("tidal") or {}
    rows = [(label, tidal.get(key)) for label, key in (("prograde", "prograde"), ("retrograde", "retrograde"))]
    rows = [(label, value) for label, value in rows if value is not None]
    if not rows:
        _missing(ax, "tidal survival not computed")
        return
    for y, (label, value) in enumerate(rows):
        ax.barh(y, value, color=PLANET_COLOR, alpha=0.35, height=0.45)
        verdict = "above: warning" if moon["radius"] > value else "within the limit"
        ax.text(value, y + 0.3, " %.3g R$_\\oplus$ (%s)" % (value, verdict), va="bottom", fontsize=7, color=INK)
    ax.axvline(moon["radius"], color=MOON_COLOR, lw=1.4)
    ax.text(moon["radius"], len(rows) - 0.35, " best_radius %.3g R$_\\oplus$" % moon["radius"], color=MOON_COLOR,
            fontsize=7.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _ in rows])
    ax.set_ylim(-0.5, len(rows) - 0.1)
    ax.set_xlim(0, max([moon["radius"]] + [value for _, value in rows]) * 1.6)
    ax.set_xlabel("moon radius (R$_\\oplus$); bar = largest moon that survives tides")
    _clean(ax)
    _title(ax, "6. tidal_survival: would such a moon survive?",
           "a warning only, it does not change the detection; generous limits (k$_2$/Q × 0.1, 1 Gyr)\n"
           "both senses are given because the orbit sense is not measured")


PANELS = (_orbit_panel, _sky_panel, _transit_panel, _epochs_panel, _alias_panel, _tidal_panel)


def moon_parameters_figure(values, fig=None, title=None, header=True):
    """Draw the six-panel moon-parameter page from `moon_parameter_values` (or the stored dict) and return it.

    Parameters
    ----------
    values : dict
        As returned by `moon_parameter_values`, or the ``moon_parameters`` entry of ``emls_results.json``.
    fig : matplotlib.figure.Figure, optional
        Figure to draw on; a new A4-landscape Figure (not attached to pyplot) by default.
    title : str, optional
        Page title.
    header : bool, optional
        Draw the title line (False when the report draws its own page header on fig).

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig = fig or Figure(figsize=PAGE_SIZE)
    grid = fig.add_gridspec(2, 3, left=0.06, right=0.98, top=0.8, bottom=0.1, hspace=0.85, wspace=0.32)
    moon = values.get("moon") or {}
    complete = None not in (moon.get("period"), moon.get("alpha"), moon.get("tau"), moon.get("radius"))
    for i, panel in enumerate(PANELS):
        ax = fig.add_subplot(grid[i // 3, i % 3])
        if not complete and panel is not _alias_panel and panel is not _tidal_panel:
            _missing(ax, "no best moon hypothesis")
            continue
        try:
            panel(ax, values)
        except Exception as error:  # one panel must not lose the page
            logging.exception("EMLS moon-parameter page: panel %d failed", i + 1)
            ax.clear()
            _missing(ax, "panel failed: %s" % type(error).__name__)
    if header:
        fig.text(0.012, 0.975, title or "Moon parameters of the best hypothesis", fontsize=11, fontweight="bold",
                 color=INK, va="top")
    fig.text(0.012, 0.93, "max_snr = %s. Values of this run; panels 1-3 are schematic (not to scale)."
             % ("n/a" if values.get("max_snr") is None else "%.3g" % values["max_snr"]), fontsize=8, color=MUTED)
    fig.text(0.012, 0.025, "Not reported: moon mass, orbit sense (a retrograde moon at α looks like a prograde one "
             "at α + π), orbit inclination and eccentricity (circular, coplanar model), error bars "
             "(the alias family is the only spread).", fontsize=7.5, color=MUTED)
    return fig


def plot_moon_parameters(results_path, output_path, title=None):
    """Redraw the page from the ``moon_parameters`` entry of an ``emls_results.json`` and save it (PNG or PDF)."""
    with open(results_path) as file:
        values = json.load(file)["moon_parameters"]
    fig = moon_parameters_figure(values, title=title)
    fig.savefig(output_path, dpi=150, facecolor="white")
    return output_path
