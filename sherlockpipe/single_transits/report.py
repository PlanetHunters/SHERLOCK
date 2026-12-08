"""
Report of the calibrated MORIARTY single-transit search: ``moriarty/<object_id>_moriarty.pdf`` (A4 landscape, with the
SHERLOCK header and logo of the other reports) and ``moriarty/cards.csv``.

Pages:

1. The target (``params_star.csv``), the settings of the run, the counts of events by verdict and how to read the cards.
2. The whole light curve and the network score, with every reported event marked in the colour of its verdict and
   numbered as in the table.
3. The table of cards of **every** event (network score >= the minimum score, 0.5 by default), from the most to the
   least worrying (the order of ``watson.single_transit_vetting.prepare_report``), with the page of each sheet.
4. One page per event, in the order of the table, red events included: the WATSON single-transit sheet.

Cards: **red** when a mandatory filter of the calibrated search fails (the a priori rules or the fit, the S/N corrected
for red noise, the transit shape, the distance to a gap, the background veto); **amber** when an optional check warns
(centroids, pointing, asteroids, neighbours, the location of the dip, the other epochs...) or when the network score is
below its calibrated threshold; green: nothing to report; grey: not measured; blue: information.

The report must never break a SHERLOCK run: WATSON and ``reportlab`` are imported lazily, every section is built on its
own (a failed section becomes a short paragraph that says why), and the PDF is written aside and then renamed.
:func:`write_moriarty_report` never raises.
"""
import logging
import os
import sys
import tempfile

import numpy as np
import pandas as pd

from sherlockpipe.single_transits.search import CARDS_FILE, MANDATORY_PASS_COLUMNS, mandatory_verdict, \
    report_file_name

INK = "#1f2933"
MUTED = "#6b7785"
GRID = "#e3e7ec"
ACCENT = "#2a6f97"
#: Colours of the verdicts when the cards are not available (the hex colours of ``watson`` ``CARD_COLOURS``).
VERDICT_COLOURS = {"red": "#c0392b", "amber": "#d9a21b", "green": "#2f8f5b", "blue": "#2a6f97", "grey": "#9aa5b1"}
LOGO_IMAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "resources", "images", "sherlock3.png")
#: Short names of the cards for the header of the table.
CARD_SHORT_TITLES = {"Network": "Network", "Rules": "Rules", "S/N red": "S/N red", "Shape ΔBIC": "Shape",
                     "Gap distance": "Gaps", "Background": "Backgr.", "Centroids": "Centr.", "Pointing": "Pointing",
                     "Asteroids": "Asteroids", "Neighbours": "Neighb.", "FFI photometry": "FFI phot.",
                     "Dip location": "Location", "TOI / CTOI": "TOI/CTOI", "Other epochs": "Epochs"}
MANDATORY_NAMES = {"pass_rules": "Rules", "pass_snr_red": "S/N red", "pass_shape": "Shape",
                   "pass_gap": "Gap distance", "pass_background": "Background"}
SHEET_DPI = 170


def _fmt(value, spec, empty="–"):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return empty
    return empty if not np.isfinite(value) else format(value, spec)


def _short(text, n=12):
    text = str(text)
    return text if len(text) <= n else text[:n - 1] + "…"


def _ascii(text):
    """Text for the standard PDF fonts, which have no Greek letters nor symbols (ΔBIC -> dBIC)."""
    for symbol, plain in (("Δ", "d"), ("δ", "d"), ("★", "*"), ("≥", ">="), ("≤", "<="), ("±", "+/-"), ("σ", "sigma"),
                          ("×", "x"), ("°", " deg"), ("…", "..."), ("⊙", "sun")):
        text = str(text).replace(symbol, plain)
    return text


def _escape(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _version(distribution, module=None):
    """Version of the imported package (its ``__version__``), else of the installed distribution."""
    try:
        import importlib
        found = getattr(importlib.import_module(module), "__version__", None) if module else None
        if found:
            return str(found)
        from importlib.metadata import version
        return version(distribution)
    except Exception:
        return "?"


def _atomic_write_text(path, text):
    directory = os.path.dirname(os.path.abspath(path))
    handle, partial = tempfile.mkstemp(dir=directory, suffix=".partial")
    try:
        with os.fdopen(handle, "w") as f:
            f.write(text)
        os.chmod(partial, 0o644)
        os.replace(partial, path)
    finally:
        if os.path.exists(partial):
            os.remove(partial)


def watson_star(star_df):
    """``watson`` ``Star`` from ``params_star.csv`` (used offline; online, WATSON queries the TIC)."""
    from watson.single_transit_vetting import Star
    if star_df is None or len(star_df) == 0:
        return Star()
    row = star_df.iloc[0]

    def number(name):
        return float(pd.to_numeric(row.get(name, np.nan), errors="coerce"))
    return Star(ra=number("ra"), dec=number("dec"), teff=number("Teff_star"), radius=number("R_star"),
                mass=number("M_star"))


def figure_light_curve(frame, events, verdicts, labels, score_table, path, max_groups=9, gap_days=5.0):
    """
    The light curve (1-h bins over the cadences) and the network score, one panel per group of data separated by
    more than ``gap_days``, with each event shaded in the colour of its verdict and labelled with its number.
    Returns the paths written (one figure per ``max_groups`` groups).
    """
    from matplotlib.figure import Figure
    time = frame["time"].to_numpy(dtype=float)
    flux = frame["flux"].to_numpy(dtype=float)
    good = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[good], flux[good]
    cuts = np.where(np.diff(time) > gap_days)[0]
    edges = np.concatenate([[0], cuts + 1, [len(time)]])
    groups = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] > edges[i]]
    paths = []
    for chunk_start in range(0, len(groups), max_groups):
        chunk = groups[chunk_start:chunk_start + max_groups]
        cols = min(3, len(chunk))
        rows = int(np.ceil(len(chunk) / cols))
        figure = Figure(figsize=(11.0, min(2.4 * rows + 0.3, 6.9)))
        grid = figure.add_gridspec(rows, cols, hspace=0.32, wspace=0.18, left=0.06, right=0.99, top=0.98,
                                   bottom=0.42 / (2.4 * rows + 0.3) + 0.03)
        for k, (a, b) in enumerate(chunk):
            r, c = divmod(k, cols)
            cell = grid[r, c].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.06)
            ax = figure.add_subplot(cell[0])
            ax_score = figure.add_subplot(cell[1], sharex=ax)
            t, f = time[a:b], flux[a:b]
            ax.plot(t, f, ".", ms=0.6, color="#c9d1da", rasterized=True)
            bins = np.arange(t[0], t[-1] + 1 / 24, 1 / 24)
            index = np.digitize(t, bins)
            counts = np.bincount(index, minlength=len(bins) + 1)
            sums = np.bincount(index, weights=f, minlength=len(bins) + 1)
            centres = np.bincount(index, weights=t, minlength=len(bins) + 1)
            ok = counts >= 3
            ax.plot(centres[ok] / counts[ok], sums[ok] / counts[ok], ".", ms=1.6, color=INK)
            lo, hi = np.nanpercentile(f, [0.5, 99.5])
            pad = (hi - lo) * 0.15
            ax.set_ylim(lo - pad, hi + pad)
            if score_table is not None and len(score_table):
                sel = (score_table["time"] >= t[0]) & (score_table["time"] <= t[-1])
                ax_score.plot(score_table.loc[sel, "time"], score_table.loc[sel, "score"], "-", lw=0.5,
                              color=ACCENT, rasterized=True)
            ax_score.set_ylim(-0.05, 1.05)
            ax_score.axhline(0.5, color=MUTED, lw=0.5, ls=":")
            for (_, event), verdict, label in zip(events.iterrows(), verdicts, labels):
                if not t[0] - 1 <= event["t0"] <= t[-1] + 1:
                    continue
                half = max(float(event.get("duration_h", 0) or 0) / 48, 0.1)
                colour = VERDICT_COLOURS.get(verdict, VERDICT_COLOURS["grey"])
                for axis in (ax, ax_score):
                    axis.axvspan(event["t0"] - half, event["t0"] + half, color=colour, alpha=0.35, lw=0)
                ax.text(event["t0"], 0.97, str(label), transform=ax.get_xaxis_transform(), ha="center", va="top",
                        fontsize=6, color=colour, fontweight="bold")
            ax.tick_params(labelsize=6, labelbottom=False)
            ax_score.tick_params(labelsize=6)
            if c == 0:
                ax.set_ylabel("flux", fontsize=7)
                ax_score.set_ylabel("score", fontsize=7)
            if k >= len(chunk) - cols:
                ax_score.set_xlabel("BTJD", fontsize=7)
        out = path if chunk_start == 0 else path.replace(".png", f"_{chunk_start // max_groups + 1}.png")
        figure.savefig(out, dpi=170)
        paths.append(out)
    return paths


def _anchor(key, pages):
    """Zero-size flowable that records in ``pages`` the page where it is drawn and leaves a link target there."""
    from reportlab.platypus import Flowable

    class Anchor(Flowable):
        def __init__(self):
            super().__init__()
            self.width = self.height = 0

        def draw(self):
            pages[key] = self.canv.getPageNumber()
            self.canv.bookmarkPage(key)
    return Anchor()


class MoriartyReport:
    """
    Builds the MORIARTY report of one run.

    Parameters
    ----------
    moriarty_dir : str
        Output directory of the run.
    object_id : str
        Name of the target.
    events : pandas.DataFrame
        The events of :func:`exoml.santo.single_transits.search_star` (``events.csv``).
    frame : pandas.DataFrame
        Light curve of the WATSON sheets (:func:`sherlockpipe.single_transits.search.watson_frame`).
    star_df : pandas.DataFrame, optional
        ``params_star.csv``.
    score_table : pandas.DataFrame, optional
        ``time`` and ``score`` of the network.
    known_transits : list, optional
        The masked ``KnownTransit``.
    settings : dict, optional
        Settings of the run, shown on the first page.
    online : bool
        Whether WATSON queries the online services.
    pixels : dict, optional
        {object_id: target pixel files or directories} for the pixel cards (SHERLOCK's ``tpfs/``); TESScut is
        queried only for the events no local file covers.
    known_events : pandas.DataFrame, optional
        The events of the search at a known transit: listed on the first page with the known transits, without cards
        or pages (``events`` holds the others).
    """

    def __init__(self, moriarty_dir, object_id, events, frame, star_df=None, score_table=None, known_transits=(),
                 settings=None, online=True, pixels=None, known_events=None):
        self.moriarty_dir = moriarty_dir
        self.object_id = object_id
        self.events = events.reset_index(drop=True) if events is not None else pd.DataFrame()
        self.frame = frame
        self.star_df = star_df
        self.score_table = score_table
        self.known_transits = list(known_transits or [])
        self.settings = dict(settings or {})
        self.online = online
        self.pixels = pixels
        self.known_events = known_events.reset_index(drop=True) if known_events is not None else pd.DataFrame()
        self.rows = None            # [(event, inputs, chips)] of WATSON, most worrying first
        self.order = list(range(len(self.events)))   # rows of self.events in the order of the table and the pages
        self.verdicts = [mandatory_verdict(row) for _, row in self.events.iterrows()]
        self.cards_error = None
        self.styles = None

    # ------------------------------------------------------------------ data
    def prepare_cards(self):
        """The WATSON cards of every event. On failure the report falls back to the pass columns of the search."""
        try:
            from watson.single_transit_vetting import SingleTransitEvent, prepare_report, verdict
            if len(self.events) == 0:
                self.rows = []
                return self.rows
            events = [SingleTransitEvent.from_row(row) for _, row in self.events.iterrows()]
            index_of = {id(event): index for index, event in enumerate(events)}   # prepare_report keeps the objects
            for event in events:
                event.object_id = self.object_id
            scores = None
            if self.score_table is not None and len(self.score_table):
                series = (self.score_table["time"].to_numpy(), self.score_table["score"].to_numpy())
                scores = {(self.object_id, event.t0): series for event in events}
            stars = None if self.online else {self.object_id: watson_star(self.star_df)}
            try:
                self.rows = prepare_report(events, {self.object_id: self.frame}, stars=stars, scores=scores,
                                           online=self.online, pixels=self.pixels)
            except TypeError:   # a WATSON without local pixel files: the pixel cards come from TESScut
                self.rows = prepare_report(events, {self.object_id: self.frame}, stars=stars, scores=scores,
                                           online=self.online)
            self.order = [index_of[id(event)] for event, _, _ in self.rows]
            by_index = {index_of[id(event)]: verdict(chips) for event, _, chips in self.rows}
            self.verdicts = [by_index.get(k, "grey") for k in range(len(self.events))]
        except Exception as error:
            logging.exception("MORIARTY report: the WATSON cards could not be computed")
            self.cards_error = f"{type(error).__name__}: {error}"
            self.rows = None
            self.order = sorted(range(len(self.events)),
                                key=lambda k: ({"red": 0, "amber": 1, "green": 2}.get(self.verdicts[k], 3),
                                               self.events.loc[k, "t0"]))
        return self.rows

    def numbers(self):
        """Number of each event (1 = first of the table) by row of :attr:`events`."""
        return {index: rank for rank, index in enumerate(self.order, 1)}

    def write_cards(self, pages=None):
        """``cards.csv``: ``watson.single_transit_vetting.cards_table`` plus the ``page`` of the sheet of each event."""
        if self.rows is None:
            return None
        from watson.single_transit_vetting import cards_table
        table = cards_table(self.rows)
        if len(table.columns) == 0:   # no event: the header only
            table = pd.DataFrame(columns=["rank", "object_id", "t0", "verdict"])
        if pages is not None:
            table.insert(1, "page", [pages.get(f"event{rank}") for rank in range(1, len(table) + 1)])
        path = os.path.join(self.moriarty_dir, CARDS_FILE)
        _atomic_write_text(path, table.to_csv(index=False))
        return path

    # ------------------------------------------------------------------ pages
    def _styles(self):
        from reportlab.lib import colors
        from reportlab.lib.styles import ParagraphStyle
        base = ParagraphStyle("base", fontName="Helvetica", fontSize=8.5, leading=11, textColor=colors.HexColor(INK))
        return {"base": base,
                "small": ParagraphStyle("small", parent=base, fontSize=7.5, leading=9.5, textColor=colors.HexColor(MUTED)),
                "cell": ParagraphStyle("cell", parent=base, fontSize=6, leading=7, alignment=1,
                                       textColor=colors.white),
                "link": ParagraphStyle("link", parent=base, fontSize=6.5, leading=7.5, alignment=1),
                "head": ParagraphStyle("head", parent=base, fontName="Helvetica-Bold", fontSize=6, leading=7,
                                       alignment=1, textColor=colors.HexColor(MUTED)),
                "h2": ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=9.5,
                                     textColor=colors.HexColor(ACCENT), spaceBefore=6, spaceAfter=3)}

    def _table(self, rows, widths, header=True, extra_style=None):
        from reportlab.lib import colors
        from reportlab.platypus import Table, TableStyle
        table = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
        style = [("FONTNAME", (0, 0), (-1, -1), "Helvetica"), ("FONTSIZE", (0, 0), (-1, -1), 8),
                 ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)), ("TOPPADDING", (0, 0), (-1, -1), 2),
                 ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                 ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor(GRID))]
        if header:
            style += [("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                      ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(MUTED))]
        table.setStyle(TableStyle(style + (extra_style or [])))
        return table

    def _failed(self, name, error):
        from reportlab.platypus import Paragraph
        logging.warning(f"MORIARTY report: section '{name}' failed ({error})")
        return [Paragraph(f"<b>{_escape(name)}</b>: not available ({_escape(type(error).__name__)}: "
                          f"{_escape(error)})", self.styles["small"])]

    def _star_rows(self):
        if self.star_df is None or len(self.star_df) == 0:
            return [["Star", ""], ["params_star.csv", "not found"]]
        s = self.star_df.iloc[0]

        def pm(name, nd=3):
            return f"{_fmt(s.get(name), f'.{nd}f')} +{_fmt(s.get(name + '_uerr'), f'.{nd}f')}/" \
                   f"-{_fmt(s.get(name + '_lerr'), f'.{nd}f')}"
        return [["Star", ""], ["Object", str(s.get("obj_id", self.object_id))],
                ["RA / Dec (deg)", f"{_fmt(s.get('ra'), '.4f')} / {_fmt(s.get('dec'), '.4f')}"],
                ["R* (Rsun)", pm("R_star")], ["M* (Msun)", pm("M_star")],
                ["Teff (K)", _fmt(s.get("Teff_star"), ".0f")], ["log g", _fmt(s.get("logg"), ".2f")],
                ["V / J / H / K", " / ".join(_fmt(s.get(k), ".2f") for k in ("v", "j", "h", "k"))]]

    def _settings_rows(self):
        try:
            from exoml.santo.single_transits import search as calibration
            thresholds = (f"{calibration.FAST_NETWORK_THRESHOLD:g} below {calibration.SLOW_NETWORK_CADENCE_S:g} s, "
                          f"{calibration.SLOW_NETWORK_THRESHOLD:g} from it")
            snr, shape = f">= {calibration.MIN_SNR_RED:g}", f">= {calibration.MIN_SHAPE_DBIC:.2f}"
            gap = f">= {calibration.GAP_VETO_DAYS:g} d from a gap >= {calibration.GAP_VETO_MIN_GAP_DAYS:g} d or an edge"
            background = (f"vetoed when {calibration.BACKGROUND_MIN_FRACTION:g} < rise/depth < "
                          f"{calibration.BACKGROUND_MAX_FRACTION:g} and p < {calibration.BACKGROUND_MAX_P:g}")
        except Exception:
            thresholds = snr = shape = gap = background = "?"
        cadences = sorted({round(float(c)) for c in self.events.get("cadence_s", pd.Series(dtype=float)).dropna()})
        known = self.settings.get("known_transits") or []
        model = str(self.settings.get("model", "?"))
        return [["Run", ""], ["Light curve", str(self.settings.get("lc_file", "?"))],
                ["Cadence of the events (s)", ", ".join(str(c) for c in cadences) or "–"],
                ["Known transits", f"{len(known)} (table below)" if known else "none"],
                ["Rules coverage", self._coverage_text()],
                ["Events reported", f"network score >= {self.settings.get('min_score', 0.5):g}"],
                ["Network threshold (amber)", thresholds], ["S/N red (red)", snr], ["Shape dBIC (red)", shape],
                ["Gap distance (red)", gap], ["Background (red)", background],
                ["Online checks", "yes" if self.online else "no (--offline)"],
                ["Model", _short(os.path.basename(model), 40)],
                ["Versions", f"exoml {_version('exoml', 'exoml')}, dearwatson {_version('dearwatson', 'watson')}"]]

    def _known_rows(self):
        """One row per known transit: its period, how many of its transits fall on the light curve, and the events of
        the search at it (the known transits that the network recovers)."""
        from exoml.santo.single_transits import close_to_known_transit
        time = np.sort(self.frame["time"].to_numpy(dtype=float)) if self.frame is not None and len(self.frame) else \
            np.array([])
        rows = [["Known transit", "Period (d)", "Transits on the light curve", "Events of the network",
                 "Highest score"]]
        for transit in self.known_transits:
            if len(time) and np.isfinite(transit.period) and transit.period > 0:
                first = np.floor((time[0] - transit.epoch) / transit.period)
                last = np.ceil((time[-1] - transit.epoch) / transit.period)
                centres = transit.epoch + transit.period * np.arange(first, last + 1)
            else:
                centres = np.array([transit.epoch])
            on_curve = 0
            if len(time) > 1:
                index = np.clip(np.searchsorted(time, centres), 1, len(time) - 1)
                nearest = np.minimum(np.abs(time[index] - centres), np.abs(time[index - 1] - centres))
                on_curve = int(np.sum(nearest < transit.duration / 2))
            on_text = "removed by the run" if on_curve == 0 and "masked by the run" in transit.name else str(on_curve)
            found = [row for _, row in self.known_events.iterrows()
                     if close_to_known_transit(float(row["t0"]), [transit]) is not None] \
                if len(self.known_events) else []
            best = max((float(row["max_score"]) for row in found), default=np.nan)
            rows.append([_short(transit.name, 48), _fmt(transit.period, ".5f"), on_text, str(len(found)),
                         _fmt(best, ".2f")])
        return rows

    def _coverage_text(self):
        coverage = self.settings.get("coverage")
        if not coverage:
            return "–"
        return ", ".join(f"{float(d):g} h: {100 * float(f):.0f}%" for d, f in coverage.items())

    def _summary_rows(self):
        counts = {name: self.verdicts.count(name) for name in ("red", "amber", "green", "grey")}
        passed = int(self.events["candidate"].sum()) if "candidate" in self.events and len(self.events) else 0
        return [["Events", ""], ["Reported", str(len(self.events))],
                ["Pass every calibrated filter", str(passed)],
                ["Red / amber / green / grey", " / ".join(str(counts[k]) for k in ("red", "amber", "green", "grey"))]]

    def section_cover(self, width):
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.platypus import Paragraph, Spacer, Table
        left = [self._table(self._star_rows(), [3.6 * cm, 6.2 * cm]), Spacer(1, 8),
                self._table(self._summary_rows(), [5.0 * cm, 4.8 * cm])]
        right_width = width - 10.4 * cm
        right = [self._table(self._settings_rows(), [4.4 * cm, right_width - 4.4 * cm])]
        cell = [("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]
        story = [Table([[Table([[f] for f in left], colWidths=[10 * cm], style=cell),
                         Table([[f] for f in right], colWidths=[right_width], style=cell)]],
                       colWidths=[10.4 * cm, right_width], style=[("VALIGN", (0, 0), (-1, -1), "TOP")] + cell)]
        if self.known_transits:
            try:
                story += [Spacer(1, 8), self._table(self._known_rows(), [8.0 * cm, 2.6 * cm, 4.4 * cm, 3.8 * cm,
                                                                         2.6 * cm])]
            except Exception as error:
                story += self._failed("known transits", error)
        story += [Spacer(1, 10), Paragraph("How to read this report", self.styles["h2"])]
        legend = " · ".join(f'<font color="{VERDICT_COLOURS[k]}"><b>{k}</b></font>' for k in VERDICT_COLOURS)
        texts = [
            f"MORIARTY scores every cadence of the light curve with the fine-tuned SANTO network and runs the chain of the "
            f"calibrated single-transit catalogue search (exoml): network regions, a priori rules, characterization and "
            f"the calibrated decision. <b>Every event whose network score reaches "
            f"{self.settings.get('min_score', 0.5):g} is reported</b>, with its cards ({legend}).",
            "<b>Red</b>: a mandatory filter of the calibrated search fails: the a priori rules or the fit (Rules), the "
            "S/N corrected for red noise, the transit shape against a step, a sinusoid and a polynomial, the distance "
            "to a long gap or a segment edge, or the background veto. <b>Amber</b>: an optional check warns (centroids, "
            "pointing, known asteroids, neighbours, the photometry and location of the dip in the pixels (the target "
            "pixel files of the run, or full-frame images where there are none), "
            "the other epochs...), even strongly (its note says <i>strong</i>), or the network score is below its "
            "calibrated threshold. Green: nothing to report. Grey: not measured. Blue: information (a TOI or other dips).",
            "The table orders the events from the most to the least worrying (a red card counts 3, an amber card 1) and "
            "numbers them; the light curve uses the same numbers. <b>Every event has its own page</b> after the table, in "
            "the same order, red events included; the page column of the table links to it.",
            "The two shared-time vetoes of the catalogue search (events at the same time on many stars, which come from "
            "the spacecraft) need many stars observed at the same time and are <b>not applied</b> to one star: check "
            "whether other stars of the same sector show a dip at the same time before trusting an event.",
            "<b>Rules coverage</b>: the fraction of the observed time where the a priori rules of the calibrated search "
            "would accept a new transit of 1, 2 or 4 h. The rest is lost to data gaps and to the known transits: the "
            "gap rule counts the cadences of a known transit (the candidates of --candidates, the masks of the run, the catalogue objects) as missing "
            "data, so a star with a short-period planet keeps only part of its light curve open to new single transits. "
            "The events at a known transit (the masked candidates, the masks of the run and the objects of interest of "
            "the target in the TOI, CTOI, KOI and K2 catalogues of SHERLOCK) are not new: they are counted in the table "
            "of known transits, which shows how many of them the network recovers, and have neither cards nor pages; "
            "events.csv keeps them.",
            "The background card adds the background of lc_data.csv back to the flux of lcbuilder, which is the "
            "PDCSAP flux (no SAP flux is kept): a crowded aperture makes that check approximate. The calibrated "
            "background veto itself is the one of the search.",
        ]
        if self.cards_error:
            texts.append(f'<font color="{VERDICT_COLOURS["red"]}">The WATSON cards could not be computed '
                         f"({_escape(self.cards_error)}): the verdicts come from the mandatory filters of the search "
                         f"only and there are no sheets.</font>")
        story += [Paragraph(text, self.styles["base"]) for text in texts]
        return story

    def section_light_curve(self, width, tmp_dir):
        from reportlab.platypus import Image, Paragraph
        from PIL import Image as PilImage
        numbers = self.numbers()
        labels = [numbers.get(k, k + 1) for k in range(len(self.events))]
        paths = figure_light_curve(self.frame, self.events, self.verdicts, labels, self.score_table,
                                   os.path.join(tmp_dir, "light_curve.png"))
        story = [Paragraph("Light curve and network score, with the reported events (numbers of the table)",
                           self.styles["h2"])]
        for path in paths:
            with PilImage.open(path) as image:
                w, h = image.size
            height = min(width * h / w, 16.3 * 28.35)
            story.append(Image(path, width=height * w / h, height=height))
        return story

    def section_cards(self, width, pages):
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.platypus import Paragraph
        story = [Paragraph(f"Cards of the {len(self.events)} reported events, most worrying first", self.styles["h2"])]
        if len(self.events) == 0:
            return story + [Paragraph(f"No event reached the network score {self.settings.get('min_score', 0.5):g}.",
                                      self.styles["base"])]
        head = self.styles["head"]
        info = ["Page", "#", "t0 (BTJD)", "Dur. (h)", "Depth (ppt)", "S/N red", "Score", "Verdict"]
        info_widths = [0.95, 0.6, 1.75, 1.05, 1.35, 1.05, 0.95, 1.25]
        style = [("ALIGN", (0, 0), (-1, -1), "CENTER"), ("FONTSIZE", (0, 0), (-1, -1), 6.5),
                 ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                 ("LEFTPADDING", (0, 0), (-1, -1), 1), ("RIGHTPADDING", (0, 0), (-1, -1), 1)]
        if self.rows is not None:
            names = []
            for _, _, chips in self.rows:
                for chip in chips:
                    if chip.title not in names:
                        names.append(chip.title)
            records = [(event, chips) for event, _, chips in self.rows]
        else:
            names = list(MANDATORY_NAMES.values()) + ["Network"]
            records = [(self.events.loc[k], None) for k in self.order]
        card_width = (width / cm - sum(info_widths)) / max(len(names), 1)
        rows = [[Paragraph(label, head) for label in info] +
                [Paragraph(CARD_SHORT_TITLES.get(name, name), head) for name in names]]
        for r, (event, chips) in enumerate(records, 1):
            get = (lambda key: getattr(event, key, np.nan)) if chips is not None else (lambda key: event.get(key))
            index = self.order[r - 1]
            verdict = self.verdicts[index]
            page = pages.get(f"event{r}") if pages else None
            page_cell = Paragraph(f'<a href="#event{r}" color="{ACCENT}"><u>{page}</u></a>', self.styles["link"]) \
                if page else "–"
            row = [page_cell, str(r), _fmt(get("t0"), ".3f"), _fmt(get("duration_h"), ".2f"),
                   _fmt(get("depth_ppt"), ".2f"), _fmt(get("snr_red"), ".1f"), _fmt(get("max_score"), ".2f"),
                   Paragraph(verdict, self.styles["cell"])]
            style.append(("BACKGROUND", (7, r), (7, r), colors.HexColor(VERDICT_COLOURS.get(verdict, "#9aa5b1"))))
            if chips is not None:
                by_name = {chip.title: chip for chip in chips}
                for j, name in enumerate(names):
                    chip = by_name.get(name)
                    if chip is None:
                        row.append("")
                        continue
                    row.append(Paragraph(_escape(_short(_ascii(chip.short or chip.value))), self.styles["cell"]))
                    style.append(("BACKGROUND", (len(info) + j, r), (len(info) + j, r), colors.HexColor(chip.color)))
            else:
                for j, column in enumerate(list(MANDATORY_NAMES) + ["pass_network"]):
                    passed = bool(event.get(column, True))
                    colour = VERDICT_COLOURS["green"] if passed else \
                        VERDICT_COLOURS["amber" if column == "pass_network" else "red"]
                    row.append(Paragraph("pass" if passed else "fail", self.styles["cell"]))
                    style.append(("BACKGROUND", (len(info) + j, r), (len(info) + j, r), colors.HexColor(colour)))
            rows.append(row)
        style.append(("LINEBELOW", (0, 0), (-1, -1), 0.6, colors.white))
        style.append(("LINEAFTER", (len(info), 1), (-1, -1), 0.6, colors.white))
        table = self._table(rows, [w * cm for w in info_widths] + [card_width * cm] * len(names), extra_style=style)
        note = "Card values are shortened; cards.csv holds every value and note." if self.rows is not None else \
            "Without the WATSON cards the table shows the filters of the search: red when a mandatory filter fails, " \
            "amber when the network score is below its calibrated threshold."
        return story + [table, Paragraph(note, self.styles["small"])]

    def sheet_images(self, tmp_dir):
        """PNG of the WATSON sheet of every event, in the order of the table (None where it failed, with why)."""
        from watson.single_transit_vetting import draw_sheet, figure_image
        images = []
        for rank, (event, inputs, _) in enumerate(self.rows, 1):
            if inputs is None:
                images.append((None, "the light curve of the event could not be prepared"))
                continue
            try:
                fig = draw_sheet(inputs, header=False)
                path = os.path.join(tmp_dir, f"sheet_{rank}.png")
                figure_image(fig, path, dpi=SHEET_DPI)
                images.append((path, None))
            except Exception as error:
                logging.warning(f"MORIARTY report: the sheet of event {rank} (t0 {event.t0:.3f}) failed ({error})")
                images.append((None, f"{type(error).__name__}: {error}"))
        return images

    def section_events(self, width, height, images, pages):
        from reportlab.platypus import Image, PageBreak, Paragraph
        from PIL import Image as PilImage
        story = []
        for rank, ((event, _, chips), (path, why)) in enumerate(zip(self.rows, images), 1):
            index = self.order[rank - 1]
            verdict = self.verdicts[index]
            red = [_ascii(c.title) for c in chips if c.color.lower() == VERDICT_COLOURS["red"]]
            amber = [_ascii(c.title) for c in chips if c.color.lower() == VERDICT_COLOURS["amber"]]
            detail = (f" · fails: {', '.join(red)}" if red else "") + (f" · warns: {', '.join(amber)}" if amber else "")
            title = (f'Event {rank} of {len(self.rows)} · t0 {event.t0:.4f} BTJD · '
                     f'<font color="{VERDICT_COLOURS.get(verdict, MUTED)}"><b>{verdict}</b></font>{_escape(detail)}')
            story += [PageBreak(), _anchor(f"event{rank}", pages), Paragraph(title, self.styles["h2"])]
            if path is None:
                story.append(Paragraph(f"Sheet not available: {_escape(why)}", self.styles["base"]))
                continue
            with PilImage.open(path) as image:
                w, h = image.size
            scale = min(width / w, (height - 1.2 * 28.35) / h)
            story.append(Image(path, width=w * scale, height=h * scale))
        return story

    # ------------------------------------------------------------------ document
    def _header(self, canvas, doc):
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.units import cm
        page_width, page_height = landscape(A4)
        canvas.saveState()
        if os.path.exists(LOGO_IMAGE):
            canvas.drawImage(LOGO_IMAGE, 1.2 * cm, page_height - 1.7 * cm, height=1.1 * cm, width=1.1 * cm,
                             mask="auto", preserveAspectRatio=True)
        canvas.setFont("Helvetica-Bold", 14)
        canvas.setFillColor(colors.HexColor(INK))
        canvas.drawString(2.7 * cm, page_height - 1.15 * cm, f"{self.object_id} · Single transits (MORIARTY)")
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor(MUTED))
        version = getattr(sys.modules.get("sherlockpipe"), "__version__", "")
        canvas.drawString(2.7 * cm, page_height - 1.55 * cm,
                          f"Calibrated single-transit search and WATSON cards · SHERLOCK {version}")
        canvas.setStrokeColor(colors.HexColor(GRID))
        canvas.line(1.2 * cm, page_height - 1.9 * cm, page_width - 1.2 * cm, page_height - 1.9 * cm)
        canvas.drawString(1.2 * cm, 0.7 * cm, "Powered by MORIARTY (exoml), WATSON & ReportLab")
        canvas.drawRightString(page_width - 1.2 * cm, 0.7 * cm, f"page {doc.page}")
        canvas.restoreState()

    def _story(self, width, height, tmp_dir, images, pages):
        from reportlab.platypus import PageBreak
        story = []
        sections = [("Target and settings", lambda: self.section_cover(width)),
                    ("Light curve", lambda: [PageBreak()] + self.section_light_curve(width, tmp_dir)),
                    ("Table of cards", lambda: [PageBreak()] + self.section_cards(width, pages))]
        if self.rows:
            sections.append(("Event sheets", lambda: self.section_events(width, height, images, pages)))
        for name, section in sections:
            try:
                story += section()
            except Exception as error:
                logging.exception(f"MORIARTY report: section '{name}' failed")
                story += self._failed(name, error)
        return story

    def create(self):
        """Computes the cards, writes ``cards.csv`` and the PDF. Returns the PDF path (it may raise: see
        :func:`write_moriarty_report`)."""
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.units import cm
        from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate
        self.styles = self._styles()
        self.prepare_cards()
        page_width, page_height = landscape(A4)
        width, height = page_width - 2.4 * cm, page_height - 3.2 * cm
        path = os.path.join(self.moriarty_dir, report_file_name(self.object_id))
        with tempfile.TemporaryDirectory() as tmp_dir:
            images = []
            if self.rows:
                try:
                    images = self.sheet_images(tmp_dir)
                except Exception as error:
                    logging.exception("MORIARTY report: the sheets could not be drawn")
                    images = [(None, f"{type(error).__name__}: {error}")] * len(self.rows)
            partial = path + ".partial"
            pages = {}
            try:
                # two passes: the first one finds the page of every sheet, the second one writes it in the table
                for _ in range(2):
                    found = {}
                    frame = Frame(1.2 * cm, 1.1 * cm, width, height, id="main", leftPadding=0, rightPadding=0,
                                  topPadding=0, bottomPadding=0)
                    doc = BaseDocTemplate(partial, pagesize=landscape(A4), leftMargin=1.2 * cm, rightMargin=1.2 * cm,
                                          topMargin=2.1 * cm, bottomMargin=1.1 * cm, title=f"{self.object_id} MORIARTY",
                                          pageTemplates=[PageTemplate(id="moriarty", frames=frame, onPage=self._header)])
                    doc.build(self._story(width, height, tmp_dir, images, _PageMap(pages, found)))
                    pages = dict(found)
                os.replace(partial, path)
            finally:
                if os.path.exists(partial):
                    os.remove(partial)
        try:
            self.write_cards(pages)
        except Exception:
            logging.exception("MORIARTY report: cards.csv could not be written")
        logging.info(f"MORIARTY report written to {path}")
        return path


class _PageMap(dict):
    """Pages of the previous pass to read (``get``) and the pages of this pass to record (``__setitem__``)."""

    def __init__(self, previous, found):
        super().__init__(previous)
        self.found = found

    def __setitem__(self, key, value):
        self.found[key] = value


def write_moriarty_report(moriarty_dir, object_id, events, frame, star_df=None, score_table=None, known_transits=(),
                          settings=None, online=True, pixels=None, known_events=None):
    """
    Writes ``cards.csv`` and ``<object_id>_moriarty.pdf`` into ``moriarty_dir`` and never raises: a problem in the
    report must not stop a SHERLOCK run.

    Returns
    -------
    str or None
        The path of the PDF, or None if it could not be written.
    """
    try:
        return MoriartyReport(moriarty_dir, object_id, events, frame, star_df=star_df, score_table=score_table,
                              known_transits=known_transits, settings=settings, online=online,
                              pixels=pixels, known_events=known_events).create()
    except (Exception, SystemExit):  # some libraries exit instead of raising; KeyboardInterrupt still goes through
        logging.exception("The MORIARTY report could not be written")
        return None
