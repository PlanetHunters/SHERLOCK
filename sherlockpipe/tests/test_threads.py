"""Every pool of the package starts its workers with one BLAS thread. Checked inside real workers, not timed."""
import ast
import multiprocessing
import pathlib

import pytest

from sherlockpipe.threads import one_blas_thread_per_worker

threadpoolctl = pytest.importorskip("threadpoolctl")


def _blas_threads(_):
    return [library["num_threads"] for library in threadpoolctl.threadpool_info() if library["user_api"] == "blas"]


def test_the_workers_of_a_pool_have_one_blas_thread():
    with multiprocessing.get_context("fork").Pool(2, initializer=one_blas_thread_per_worker) as pool:
        in_workers = pool.map(_blas_threads, range(4))
    assert in_workers and all(threads and set(threads) == {1} for threads in in_workers)


def test_the_process_that_starts_the_pool_keeps_its_threads():
    before = _blas_threads(None)
    with multiprocessing.get_context("fork").Pool(1, initializer=one_blas_thread_per_worker) as pool:
        pool.map(_blas_threads, range(1))
    assert _blas_threads(None) == before


def test_without_threadpoolctl_nothing_breaks(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "threadpoolctl":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", refuse)
    one_blas_thread_per_worker()  # does not raise


def test_every_pool_of_the_package_has_the_initializer():
    """A new Pool added without the initializer is found here, whatever machine runs the test."""
    root = pathlib.Path(__file__).resolve().parents[1]
    missing = []
    for path in root.rglob("*.py"):
        if "tests" in path.parts or "regression_tests" in path.parts:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == "Pool":
                if not any(keyword.arg == "initializer" for keyword in node.keywords):
                    missing.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not missing, f"Pool without an initializer: {missing}"


def _numba_threads(_):
    import numba
    return numba.get_num_threads()


def test_the_workers_run_the_numba_kernels_with_one_thread():
    with multiprocessing.get_context("fork").Pool(2, initializer=one_blas_thread_per_worker) as pool:
        assert set(pool.map(_numba_threads, range(4))) == {1}
