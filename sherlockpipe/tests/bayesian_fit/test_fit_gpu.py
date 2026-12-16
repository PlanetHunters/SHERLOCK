"""``sherlockpipe.fit --gpu``: the option reaches the settings of every fit, and a machine that cannot do it loses nothing."""
import pytest

from sherlockpipe.bayesian_fit import run
from sherlockpipe.bayesian_fit.fitter import Fitter
from sherlockpipe.fit import fit_parse_args
from sherlockpipe.tests.bayesian_fit.fixtures import candidates_df
from sherlockpipe.tests.bayesian_fit.test_only_planets import settings_of


def written_settings(tmp_path, fit_orbit=False, **options):
    candidates = candidates_df((1, 1.5, 100.0, 0.5))
    fitter = Fitter(str(tmp_path), str(tmp_path), False, True, candidates, detrend="gp", **options)
    fitter.overwrite_settings(str(tmp_path / "settings.csv"), 4, candidates, 0.01, "multi", fit_orbit=fit_orbit)
    return settings_of((tmp_path / "settings.csv").read_text())


def test_the_fit_runs_on_the_cpu_unless_asked(tmp_path):
    assert fit_parse_args(["--candidate", "1"]).gpu is False
    assert written_settings(tmp_path)["gpu"] == "False"


def test_the_option_turns_the_gpu_on_in_the_settings(tmp_path):
    assert fit_parse_args(["--candidate", "1", "--gpu"]).gpu is True
    assert written_settings(tmp_path, gpu=True)["gpu"] == "True"


def test_alexfitter_accepts_on_the_gpu_what_sherlock_writes(tmp_path):
    from alexfitter.gpu_model import check_gpu
    settings = written_settings(tmp_path, gpu=True)
    check_gpu({"only_planets": settings["only_planets"] == "True", "ns_sample": settings["ns_sample"], "inst_phot": ["lc"],
               "inst_rv": [], "inst_rv2": [], "stellar_var_flux": "none", "baseline_flux_lc": settings["baseline_flux_lc"]})


def test_the_steps_of_the_random_walks(tmp_path):
    assert written_settings(tmp_path)["ns_walks"] == ""                              # the CPU keeps the default of dynesty
    assert written_settings(tmp_path, gpu=True)["ns_walks"] == "32"
    assert written_settings(tmp_path, gpu=True, fit_orbit=True)["ns_walks"] == ""    # the default of alexfitter on the GPU


def test_mcmc_on_the_gpu_is_refused(capsys):
    with pytest.raises(SystemExit):
        fit_parse_args(["--candidate", "1", "--gpu", "--mcmc"])
    assert "--mcmc" in capsys.readouterr().err


def test_without_a_gpu_the_previous_fit_is_kept(tmp_path, monkeypatch):
    def no_gpu():
        raise RuntimeError("no GPU here")
    monkeypatch.setattr("alexfitter.gpu_model.import_cupy", no_gpu)
    (tmp_path / "candidates.csv").write_text("period\n1.5\n")
    previous = tmp_path / "fit_[1]" / "main" / "results.txt"
    previous.parent.mkdir(parents=True)
    previous.write_text("hours of work")
    with pytest.raises(RuntimeError, match="no GPU here"):
        run.run_fit(fit_parse_args(["--object_dir", str(tmp_path), "--candidate", "1", "--gpu"]))
    assert previous.read_text() == "hours of work"
