import pytest

from sherlockpipe.search.TlsSearcher import TlsSearcher
from sherlockpipe.search.sherlock_target import SherlockTarget


def test_the_default_searcher_is_tls():
    target = SherlockTarget(object_info=None)
    assert isinstance(target.searchers["default"], TlsSearcher)


def test_the_tailed_model_is_rejected():
    with pytest.raises(ValueError, match="no longer available"):
        SherlockTarget(object_info=None, fit_method="tailed")
