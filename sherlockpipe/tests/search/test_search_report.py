import os

import pytest

import pandas as pd
import pypdfium2
from matplotlib.figure import Figure

from sherlockpipe.search import search_report


def _execution(tmp_path, scores, sheets=None):
    """An execution directory as a search leaves it. The id has brackets and spaces, as the real ones may."""
    object_dir = tmp_path / "TIC1_[2]"
    object_dir.mkdir()
    rows = [{"Object Id": "TIC 1", "run": run, "score": score, "curve": "0", "period": 1.5 * run, "t0": 1400.0,
             "duration": 90.0, "depth": 0.5, "snr": 9.0, "sde": 11.0, "fap": 0.001, "border_score": 1.0,
             "rad_p": None, "hz": "I", "harmonic": "-", "oi": None} for run, score in enumerate(scores, 1)]
    pd.DataFrame(rows).to_csv(object_dir / "candidates.csv", index=False)
    for run in (sheets if sheets is not None else range(1, len(scores) + 1)):
        (object_dir / str(run)).mkdir()
        figure = Figure(figsize=(11.69, 8.27))
        figure.text(0.5, 0.5, f"sheet {run}")
        figure.savefig(object_dir / str(run) / f"Run_{run}_SELECTED_0_TIC1_[2].png", dpi=60)
    return str(object_dir)


def _pages(path):
    document = pypdfium2.PdfDocument(path)
    return [document[number].get_textpage().get_text_range() for number in range(len(document))]


def test_one_summary_page_and_one_page_per_run(tmp_path):
    object_dir = _execution(tmp_path, [1, 1, 0])
    path = search_report.write_search_report(object_dir, "TIC1_[2]")
    assert os.path.basename(path) == "TIC1_[2]_search.pdf"
    pages = _pages(path)
    assert len(pages) == 4
    assert "3 Runs, 2 with a signal above the thresholds" in " ".join(pages[0].split())
    assert "3.00000" in pages[0] and "4.50000" in pages[0]
    assert "PDCSAP" in pages[0]
    (tmp_path / "plain").write_text("")
    assert os.stat(path).st_mode == os.stat(tmp_path / "plain").st_mode
    assert not [name for name in os.listdir(object_dir) if name.startswith("tmp")]


def test_a_missing_sheet_is_said_and_does_not_lose_the_others(tmp_path):
    object_dir = _execution(tmp_path, [1, 0], sheets=[2])
    pages = _pages(search_report.write_search_report(object_dir, "TIC1_[2]"))
    assert len(pages) == 3
    assert "Run 1: its sheet was not written" in " ".join(pages[1].split())


def test_no_runs_no_report(tmp_path):
    assert search_report.write_search_report(str(tmp_path), "TIC1") is None
    pd.DataFrame(columns=["curve", "period"]).to_csv(tmp_path / "candidates.csv", index=False)
    assert search_report.write_search_report(str(tmp_path), "TIC1") is None
    assert os.listdir(tmp_path) == ["candidates.csv"]


def test_a_failure_never_reaches_the_search(tmp_path, monkeypatch):
    object_dir = _execution(tmp_path, [1])
    monkeypatch.setattr(search_report, "_summary_table", lambda *args: 1 / 0)
    assert search_report.write_search_report(object_dir, "TIC1_[2]") is None
    assert not os.path.exists(os.path.join(object_dir, "TIC1_[2]_search.pdf"))


def test_command_line(tmp_path, capsys):
    object_dir = _execution(tmp_path, [1])
    assert search_report.main([object_dir]) == 0
    assert capsys.readouterr().out.strip().endswith("_search.pdf")
    with pytest.raises(SystemExit) as exit_code:
        search_report.main([])
    assert exit_code.value.code == 2
