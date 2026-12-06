"""The command line of the EMLS catalog driver (`python -m sherlockpipe.exomoon`) and the calls it makes to lcbuilder."""
import ast
import inspect
import pathlib

import pytest
from lcbuilder.lcbuilder_class import LcBuilder

from sherlockpipe.exomoon import __main__ as driver
from sherlockpipe.exomoon.catalog import TARGET_MIN_PERIOD, TARGET_TEFF_RANGE


def test_the_defaults_are_the_ones_of_the_documentation():
    arguments = driver.parse_arguments([])
    assert arguments.catalog == "tois"
    assert arguments.refresh_confirmed is False
    assert (arguments.min_teff, arguments.max_teff) == TARGET_TEFF_RANGE
    assert arguments.min_period == TARGET_MIN_PERIOD
    assert arguments.max_targets is None


def test_every_option_is_read_with_its_type():
    arguments = driver.parse_arguments(["--catalog", "kois", "--refresh_confirmed", "--min_teff", "4500", "--max_teff", "6000.5",
                                        "--min_period", "100", "--max_targets", "3"])
    assert arguments.catalog == "kois" and arguments.refresh_confirmed is True
    assert (arguments.min_teff, arguments.max_teff, arguments.min_period) == (4500.0, 6000.5, 100.0)
    assert arguments.max_targets == 3 and isinstance(arguments.max_targets, int)


@pytest.mark.parametrize("argv", [["--bogus"], ["--catalog", "epics"], ["--max_targets", "many"], ["--min_teff"]])
def test_what_is_not_an_option_is_refused_and_not_ignored(argv, capsys):
    with pytest.raises(SystemExit) as stopped:
        driver.parse_arguments(argv)
    assert stopped.value.code == 2
    assert "error" in capsys.readouterr().err


def test_help_answers_before_anything_is_read(capsys):
    with pytest.raises(SystemExit) as stopped:
        driver.parse_arguments(["--help"])
    assert stopped.value.code == 0
    output = capsys.readouterr().out
    for option in ("--catalog", "--refresh_confirmed", "--min_teff", "--max_teff", "--min_period", "--max_targets"):
        assert option in output


def test_the_driver_passes_lcbuilder_only_arguments_that_it_accepts():
    """
    The driver went on passing `eleanor_corr_flux` to a build_object_info that had dropped it (lcbuilder 0.27.0), and every target
    failed with a TypeError that the driver reports as "no light curve". The tests that run the driver use a stand-in that refuses
    what the real one refuses; this one reads the calls of the code, so that a branch that no test reaches is checked as well.
    """
    tree = ast.parse(pathlib.Path(driver.__file__).read_text())
    accepted = {"build_object_info": set(inspect.signature(LcBuilder.build_object_info).parameters) - {"self"},
                "build": set(inspect.signature(LcBuilder.build).parameters) - {"self"}}
    checked = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) in accepted:
            passed = {keyword.arg for keyword in node.keywords}
            assert passed <= accepted[node.func.attr], \
                f"{node.func.attr} does not accept {sorted(passed - accepted[node.func.attr])}"
            checked += 1
    assert checked >= 2
