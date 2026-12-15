"""``python -m sherlockpipe.ir`` is ``python -m tkmatrix``."""
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]


def run_module(module, arguments, cwd, path=ROOT):
    environment = dict(os.environ, MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="-1",
                       PYTHONPATH=os.pathsep.join([str(path), str(ROOT), os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, "-W", "ignore", "-m", module, *arguments], cwd=str(cwd), env=environment,
                          capture_output=True, text=True, timeout=900)


def test_the_arguments_and_the_exit_code_are_the_ones_of_tkmatrix(tmp_path):
    """A tkmatrix that only says how it was called takes the place of the real one."""
    package = tmp_path / "stub" / "tkmatrix"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "__main__.py").write_text("import json, sys\n"
                                         "if __name__ == '__main__':\n"
                                         "    print(json.dumps(sys.argv[1:]))\n"
                                         "    sys.exit(3)\n")
    arguments = ["--properties", "my file.yaml", "--dir", "out", "--preserve", "--option_of_the_future", "1"]

    run = run_module("sherlockpipe.ir", arguments, tmp_path, path=tmp_path / "stub")

    assert run.returncode == 3, run.stderr[-2000:]
    assert json.loads(run.stdout.splitlines()[-1]) == arguments


# tkmatrix asks MAST for the star even with the light curve and the star in the properties (network).
@pytest.mark.e2e
@pytest.mark.network
def test_the_reports_are_the_ones_of_tkmatrix(tmp_path):
    time = np.arange(1500, 1527, 10 / 1440)
    flux = 1 + np.random.default_rng(1).normal(0, 5e-4, len(time))
    pd.DataFrame({"time": time, "flux": flux, "flux_err": 5e-4}).to_csv(tmp_path / "lc.csv", index=False)
    (tmp_path / "properties.yaml").write_text(yaml.safe_dump({
        "TARGET": "TIC 305048087", "FILE": str(tmp_path / "lc.csv"), "AUTHOR": "SPOC", "SECTORS": [1],
        "EXPOSURE_TIME": 600, "PERIOD_GRID": [2, 4], "RADIUS_GRID": [1, 4], "PHASES": 1, "MAX_PERIOD_SEARCH": 6,
        "CPUS": 2,
        "STAR": {"MASS": 1.0, "MASS_LOWER_ERROR": 0.1, "MASS_UPPER_ERROR": 0.1, "RADIUS": 1.0,
                 "RADIUS_LOWER_ERROR": 0.05, "RADIUS_UPPER_ERROR": 0.05, "TEFF": 5700, "LUM": 1.0, "LOGG": 4.4,
                 "RA": 10.0, "DEC": 10.0, "LD_COEFFICIENTS": [0.25, 0.4]}}), encoding="utf-8")

    reports = []
    for module in ("tkmatrix", "sherlockpipe.ir"):
        output = tmp_path / module
        output.mkdir()
        run = run_module(module, ["--properties", str(tmp_path / "properties.yaml"), "--dir", str(output)], tmp_path)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        assert (output / "TIC305048087_ir_0" / "inj-rec.png").stat().st_size > 0
        reports.append(pd.read_csv(output / "TIC305048087_ir_0" / "a_tls_report.csv"))

    assert sorted(zip(reports[0]["period"], reports[0]["radius"])) == [(2, 1), (2, 4), (4, 1), (4, 4)]
    assert reports[0].set_index(["period", "radius"]).loc[(2, 4), "found"]
    pd.testing.assert_frame_equal(*reports)
