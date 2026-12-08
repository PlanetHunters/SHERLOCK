import builtins
import sys
from types import ModuleType, SimpleNamespace

import foldedleastsquares as tls
import numpy as np
import pytest

from sherlockpipe.search.GtlsSearcher import GtlsSearcher
from sherlockpipe.search.TlsSearcher import TlsSearcher

PERIOD = 4.0
EPOCH = 1.3
DURATION = 0.16
ODD_DEPTH = 0.006
EVEN_DEPTH = 0.012
PERIODS = np.linspace(3.5, 4.5, 400)


def _curve():
    """Transits of alternating depth and a gap of several periods without data."""
    time = np.arange(0.0, 54.0, 0.02)
    time = time[(time < 15.0) | (time > 36.0)]
    flux = 1 + np.random.default_rng(118).normal(0.0, 0.0005, len(time))
    epoch = np.round((time - EPOCH) / PERIOD).astype(int)
    in_transit = np.abs(time - EPOCH - epoch * PERIOD) < DURATION / 2
    flux[in_transit] -= np.where(epoch[in_transit] % 2, ODD_DEPTH, EVEN_DEPTH)
    return time, flux


def _target(engine="gpu", device=0):
    return SimpleNamespace(
        search_engine=engine, custom_transit_template=None, fit_method="default",
        period_min=3.5, period_max=4.5, t0_fit_margin=0.05, oversampling=3,
        duration_grid_step=1.1, gpu_device_id=device, cpu_cores=1,
    )


def _star():
    return SimpleNamespace(
        radius=1.0, radius_min=0.9, radius_max=1.1, mass=1.0,
        mass_min=0.9, mass_max=1.1, ld_coefficients=[0.48, 0.19],
    )


def _fake_gputls(monkeypatch, calls):
    """A gputls whose chi2 spectrum is the CPU one, so both searches start from the same numbers."""

    class FakeModel:
        def __init__(self, t, y, verbose, dy=None):
            self.t, self.y, self.dy = t, y, dy

        def power(self, **kwargs):
            calls.update(kwargs)
            options = {key: value for key, value in kwargs.items()
                       if key not in ("periods", "GPUDeviceID", "bar_location")}
            results = tls.transitleastsquares(self.t, self.y, self.dy).power(
                period_grid=kwargs["periods"], use_threads=1, show_progress_bar=False, **options)
            return SimpleNamespace(chi2=np.ma.array(results.chi2))

    module = ModuleType("gputls")
    module.gtls = FakeModel
    monkeypatch.setitem(sys.modules, "gputls", module)


def _search(searcher, engine, periods=PERIODS, device=0):
    time, flux = _curve()
    return searcher.search(_target(engine, device), time, flux, _star(), 2, None, None, 1728, periods, None)


def test_gpu_search_reports_the_same_statistics_as_the_cpu_search(monkeypatch):
    calls = {}
    _fake_gputls(monkeypatch, calls)

    gpu = _search(GtlsSearcher(), "gpu", device=2)
    cpu = _search(TlsSearcher(), "cpu")

    for name in ("period", "per_err", "duration", "t0", "depth", "depth_err", "odd_even_mismatch",
                 "depth_mean_even", "depth_mean_odd", "count", "snr", "sde", "fap", "t0s", "depths", "depths_err",
                 "in_transit"):
        np.testing.assert_allclose(getattr(gpu, name), getattr(cpu, name), rtol=1e-6, err_msg=name)
    assert calls["GPUDeviceID"] == 2
    assert np.array_equal(calls["periods"], PERIODS)


def test_gpu_search_measures_each_transit_on_its_own(monkeypatch):
    _fake_gputls(monkeypatch, {})

    result = _search(GtlsSearcher(), "gpu")

    assert result.period == pytest.approx(PERIOD, abs=0.01)
    empty = (result.t0s > 15.5) & (result.t0s < 35.5)
    assert empty.any()
    assert np.all(np.isnan(result.depths[empty]))
    assert result.count == len(result.t0s) - empty.sum()
    # Depths are in ppt and keep the difference between alternate transits
    epochs = np.round((result.t0s - EPOCH) / PERIOD).astype(int)
    truth = np.where(epochs % 2, ODD_DEPTH, EVEN_DEPTH) * 1000
    np.testing.assert_allclose(result.depths[~empty], truth[~empty], rtol=0.2)
    assert result.odd_even_mismatch > 3
    assert np.isfinite(result.fap)


def test_period_grid_is_searched_as_given(monkeypatch):
    calls = {}
    _fake_gputls(monkeypatch, calls)

    _search(GtlsSearcher(), "gpu", periods=[4.2, 3.9, 4.0])

    assert list(calls["periods"]) == [3.9, 4.0, 4.2]


def test_gpu_spectrum_is_limited_by_the_flat_line_like_the_cpu_one(monkeypatch):
    class FakeModel:
        def __init__(self, t, y, verbose, dy=None):
            self.points = len(y)

        def power(self, **kwargs):
            chi2 = np.full(len(kwargs["periods"]), 2.0 * self.points)
            chi2[len(chi2) // 2] = 0.5 * self.points
            return SimpleNamespace(chi2=np.ma.array(chi2))

    module = ModuleType("gputls")
    module.gtls = FakeModel
    monkeypatch.setitem(sys.modules, "gputls", module)

    result = _search(GtlsSearcher(), "gpu")

    time, _ = _curve()
    assert np.max(result.results.chi2) <= len(time)


@pytest.mark.parametrize("fit_method, expected", [("default", "default"), ("box", "box"), ("grazing", "grazing")])
def test_supported_templates(fit_method, expected):
    assert GtlsSearcher._template(fit_method) == expected


def test_unsupported_template_is_explicit():
    with pytest.raises(ValueError, match="only the default, box, and grazing"):
        GtlsSearcher._template("tailed")


@pytest.mark.parametrize(
    ("missing_module", "expected_message"),
    [
        (
            "gputls",
            "gputls==2.2.7.*pip install gputls==2.2.7",
        ),
        (
            "cupy",
            "requires CuPy.*matching the CUDA version",
        ),
    ],
)
def test_missing_gpu_dependency_has_specific_install_guidance(
    monkeypatch, missing_module, expected_message
):
    original_import = builtins.__import__
    missing_error = ModuleNotFoundError(
        f"No module named '{missing_module}'", name=missing_module
    )

    def import_without_gtls(name, *args, **kwargs):
        if name == "gputls":
            raise missing_error
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_gtls)
    target = SimpleNamespace(search_engine="gpu", custom_transit_template=None)
    with pytest.raises(ImportError, match=expected_message) as error:
        GtlsSearcher().search(target, np.array([]), np.array([]), None, 2,
                              None, None, 120, [1.0, 2.0], None)
    assert error.value.__cause__ is missing_error


@pytest.mark.parametrize(
    "import_error",
    [
        ModuleNotFoundError("No module named 'cupy_backends'", name="cupy_backends"),
        ImportError("incompatible gputls binary"),
    ],
)
def test_unexpected_gpu_import_errors_propagate_unchanged(monkeypatch, import_error):
    original_import = builtins.__import__

    def import_with_error(name, *args, **kwargs):
        if name == "gputls":
            raise import_error
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_with_error)
    target = SimpleNamespace(search_engine="gpu", custom_transit_template=None)
    with pytest.raises(type(import_error)) as error:
        GtlsSearcher().search(target, np.array([]), np.array([]), None, 2,
                              None, None, 120, [1.0, 2.0], None)
    assert error.value is import_error
