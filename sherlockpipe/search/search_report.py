"""
Search report.

Creates ``<object_id>_search.pdf`` (A4 landscape) in the execution directory of a SHERLOCK target: first a table with the
signal that every Run selected, then the Run sheet of each of those signals, one per page.

The report is built from ``candidates.csv`` and from the Run sheets that the search writes in the Run directories, so it
can also be generated afterwards for an existing execution (see :func:`main`). The search writes it again after every Run,
so an interrupted search has it too.
"""
import glob
import logging
import os
import sys
import tempfile

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK = "#1f2933"
MUTED = "#6b7785"
GRID = "#e3e7ec"
PASSED_BG = "#dcebf5"
MARGIN = 0.8 * cm
#: column title, candidates.csv column, format
COLUMNS = [("Run", "run", "{:.0f}"), ("Curve", "curve_name", "{}"), ("Period (d)", "period", "{:.5f}"),
           ("T0 (BTJD)", "t0", "{:.3f}"), ("Duration (min)", "duration", "{:.0f}"), ("Depth (ppt)", "depth", "{:.3f}"),
           ("SNR", "snr", "{:.1f}"), ("SDE", "sde", "{:.1f}"), ("FAP", "fap", "{:.3g}"),
           ("Border", "border_score", "{:.2f}"), ("R (Earth)", "rad_p", "{:.2f}"), ("HZ", "hz", "{}"),
           ("Harmonic of", "harmonic", "{}"), ("Known object", "oi", "{}")]


def _format(value, spec):
    if value is None or (not isinstance(value, str) and pd.isna(value)) or str(value) in ("", "None", "nan", "-"):
        return "–"
    try:
        return spec.format(value)
    except (ValueError, TypeError):
        return str(value)


def read_runs(object_dir):
    """The rows of ``candidates.csv``, one per Run, in order. Empty when the search has not selected any signal."""
    path = os.path.join(object_dir, "candidates.csv")
    if not os.path.exists(path):
        return []
    candidates = pd.read_csv(path)
    if "run" not in candidates.columns:
        return []
    return candidates.sort_values("run").to_dict("records")


def _curve_name(curve):
    """``candidates.csv`` has the number of the curve: 0 is the PDCSAP flux and N the detrend in ``lc_N.csv``."""
    number = pd.to_numeric(curve, errors="coerce")
    if pd.isna(number):
        return curve
    return "PDCSAP" if number == 0 else f"detrend {int(number)}"


def run_sheet_of(object_dir, run):
    """The sheet of the signal that a Run selected, or None. The newest, if a previous execution left another one."""
    pattern = os.path.join(glob.escape(object_dir), str(run), f"Run_{run}_SELECTED_*.png")
    sheets = glob.glob(pattern)
    return max(sheets, key=os.path.getmtime) if sheets else None


def _summary_table(runs, width):
    cell = ParagraphStyle("cell", fontName="Helvetica", fontSize=7, leading=8.5, textColor=colors.HexColor(INK))
    head = ParagraphStyle("head", parent=cell, fontName="Helvetica-Bold")
    rows = [[Paragraph(title, head) for title, _, _ in COLUMNS] + [Paragraph("Result", head)]]
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    for number, run in enumerate(runs, 1):
        passed = run.get("score") == 1
        rows.append([Paragraph(_format(run.get(column), spec), cell) for _, column, spec in COLUMNS]
                    + [Paragraph("passed" if passed else "below the thresholds", cell)])
        if passed:
            style.append(("BACKGROUND", (0, number), (-1, number), colors.HexColor(PASSED_BG)))
    table = Table(rows, colWidths=[width / len(rows[0])] * len(rows[0]), repeatRows=1)
    table.setStyle(TableStyle(style))
    return table


def create_search_report(object_dir, object_id):
    """
    :return: the path of the PDF, or None when the execution has no Run to report
    """
    runs = read_runs(object_dir)
    if not runs:
        return None
    for run in runs:
        run["curve_name"] = _curve_name(run.get("curve"))
    page_width, page_height = landscape(A4)
    width, height = page_width - 2 * MARGIN, page_height - 2 * MARGIN
    title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=colors.HexColor(INK))
    note = ParagraphStyle("note", fontName="Helvetica", fontSize=8, leading=11, textColor=colors.HexColor(MUTED))
    passed = sum(1 for run in runs if run.get("score") == 1)
    story = [Paragraph(f"{object_id} · search results", title),
             Paragraph(f"{len(runs)} Run{'s' if len(runs) != 1 else ''}, {passed} with a signal above the thresholds. "
                       "Each row is the signal that the Run selected among its detrended curves; its sheet follows. "
                       "The sheets of the other curves are in the Run directories.", note),
             Spacer(1, 0.3 * cm), _summary_table(runs, width)]
    for run in runs:
        number = int(run["run"])
        sheet = run_sheet_of(object_dir, number)
        story.append(PageBreak())
        if sheet is None:
            story.append(Paragraph(f"Run {number}: its sheet was not written (see the log of the search).", note))
            continue
        image_width, image_height = ImageReader(sheet).getSize()
        # A point less than the frame: an image of exactly its size does not fit in it for reportlab.
        scale = min((width - 12) / image_width, (height - 13) / image_height)
        story.append(Image(sheet, width=image_width * scale, height=image_height * scale))
    path = os.path.join(object_dir, f"{str(object_id).replace(' ', '')}_search.pdf")
    descriptor, temporary = tempfile.mkstemp(suffix=".pdf", dir=object_dir)
    os.close(descriptor)
    try:
        SimpleDocTemplate(temporary, pagesize=landscape(A4), leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN,
                          bottomMargin=MARGIN, title=f"{object_id} search results").build(story)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(temporary, 0o666 & ~umask)  # mkstemp makes it readable by its owner only
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return path


def write_search_report(object_dir, object_id):
    """
    Writes the search report and never raises: a problem in the report must not stop a search.

    :return: the path of the PDF, or None if it was not written
    """
    try:
        return create_search_report(object_dir, object_id)
    except (Exception, SystemExit):  # some libraries exit instead of raising; KeyboardInterrupt still goes through
        logging.exception("The search report could not be written")
        return None


def main(argv=None):
    """Creates the search report of an existing execution: ``python -m sherlockpipe.search.search_report DIR``."""
    import argparse
    parser = argparse.ArgumentParser(prog="python -m sherlockpipe.search.search_report",
                                     description="Creates the search report PDF of an existing SHERLOCK execution.")
    parser.add_argument("execution_dir", help="directory of the execution, the one with candidates.csv and the Run_<n> sheets")
    parser.add_argument("object_id", nargs="?", default=None,
                        help="name used in the title and the file name (default: the name of the directory)")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    object_dir = os.path.abspath(args.execution_dir)
    object_id = args.object_id or os.path.basename(object_dir)
    path = write_search_report(object_dir, object_id)
    print(path or "nothing written")
    return 0 if path else 1


if __name__ == "__main__":
    sys.exit(main())
