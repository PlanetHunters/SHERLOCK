"""The listing of everything the archives have for a target is only asked for in explore mode."""
import pytest
from lcbuilder.objectinfo.MissionObjectInfo import MissionObjectInfo

from sherlockpipe.search.sherlock import Sherlock
from sherlockpipe.search.sherlock_target import SherlockTarget


class _Stop(Exception):
    pass


@pytest.mark.parametrize("explore", [True, False])
def test_the_listing_is_asked_for_only_in_explore(tmp_path, monkeypatch, explore):
    monkeypatch.chdir(tmp_path)
    object_info = MissionObjectInfo([2], "TIC 1", author=["SPOC"], cadence=[120])
    target = SherlockTarget(object_info=object_info)
    sherlock = Sherlock([target], explore=explore, cache_dir=str(tmp_path) + "/", results_dir=str(tmp_path))
    asked = {}

    def build(*args, **kwargs):
        asked.update(kwargs)
        raise _Stop()
    monkeypatch.setattr(sherlock.lcbuilder, "build", build)
    with pytest.raises(_Stop):
        sherlock._Sherlock__prepare(target)
    assert asked["log_available_data"] is explore
