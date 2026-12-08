"""``Sherlock.ois_transit_masks``: the transit masks of ``INITIAL_OIS_MASK`` from the rows of the OIs catalogues."""
import numpy as np
import pandas as pd
import pytest

from lcbuilder import constants
from sherlockpipe.search.sherlock import Sherlock


def test_tois_and_ctois_are_masked_with_their_own_epoch_columns():
    ois = pd.DataFrame([
        {"OI": "TOI 237.01", "Epoch (BJD)": 2458355.25, "Period (days)": 5.43, "Duration (hours)": 1.5},
        # CTOIs keep their epoch in "Transit Epoch (BJD)": it was read as NaN and the CTOI never masked
        {"OI": "CTOI 1.01", "Epoch (BJD)": np.nan, "Transit Epoch (BJD)": 2458400.5, "Period (days)": 2.0,
         "Duration (hours)": 1.0}])
    masks = Sherlock.ois_transit_masks(ois, constants.MISSION_TESS)
    assert [m["T0"] for m in masks] == pytest.approx([1355.25, 1400.5])
    assert [m["D"] for m in masks] == pytest.approx([180.0, 120.0])          # twice the duration, in minutes
    assert [m["name"] for m in masks] == ["TOI 237.01", "CTOI 1.01"]


def test_objects_without_ephemeris_or_with_impossible_epochs_are_skipped():
    ois = pd.DataFrame([
        {"OI": "no epoch", "Epoch (BJD)": np.nan, "Period (days)": 2.0, "Duration (hours)": 1.0},
        {"OI": "single", "Epoch (BJD)": 2458400.5, "Period (days)": np.nan, "Duration (hours)": 1.0},
        {"OI": "typo", "Transit Epoch (BJD)": 24588985.7, "Period (days)": 2.0, "Duration (hours)": 1.0},
        {"OI": "no duration", "Epoch (BJD)": 2458400.5, "Period (days)": 2.0, "Duration (hours)": np.nan}])
    assert Sherlock.ois_transit_masks(ois, constants.MISSION_TESS) == []
    # a skipped object does not shift the names of the others
    kept = pd.concat([ois, pd.DataFrame([{"OI": "TOI 9.01", "Epoch (BJD)": 2458400.5, "Period (days)": 3.0,
                                         "Duration (hours)": 2.0}])])
    assert [m["name"] for m in Sherlock.ois_transit_masks(kept, constants.MISSION_TESS)] == ["TOI 9.01"]
