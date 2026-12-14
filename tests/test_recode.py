import numpy as np
import pandas as pd
import pytest

from brfss.recode import alcohol_days_per_30, days_30, fix_sas_artifacts, yes_no


def test_days_30_maps_codebook_values():
    s = pd.Series([1, 14, 30, 88, 77, 99])
    out = days_30(s)
    assert out.tolist()[:4] == [1, 14, 30, 0]       # 88 = "none" -> 0 days
    assert out.iloc[4:].isna().all()                 # 77 / 99 = don't know / refused


def test_yes_no_default_and_reversed_codes():
    assert yes_no(pd.Series([1, 2])).tolist() == [1, 0]
    assert yes_no(pd.Series([2, 1]), yes=2, no=1).tolist() == [1, 0]
    assert yes_no(pd.Series([7, 9])).isna().all()


@pytest.mark.parametrize("code, expected", [
    (107, 30.0),     # 7 days a week -> every day
    (101, 4.3),      # 1 day a week -> about 4.3 days in 30
    (215, 15.0),     # 15 days in the last 30
    (888, 0.0),      # no drinks
])
def test_alcohol_days_per_30(code, expected):
    assert alcohol_days_per_30(pd.Series([code])).iloc[0] == expected


def test_alcohol_unknown_codes_are_missing():
    assert alcohol_days_per_30(pd.Series([777, 999])).isna().all()


def test_fix_sas_artifacts_replaces_tiny_values_with_zero():
    df = pd.DataFrame({"a": [5.4e-79, 1.0, 0.0], "b": ["x", "y", "z"]})
    fixed, count = fix_sas_artifacts(df)
    assert count == 1
    assert fixed["a"].tolist() == [0.0, 1.0, 0.0]
    assert df["a"].iloc[0] != 0                      # original frame is not modified
