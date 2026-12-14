import numpy as np
import pandas as pd

from brfss.features import SLEEP_LABELS, frequent_mental_distress, sleep_category


def test_target_threshold_is_14_days():
    out = frequent_mental_distress(pd.Series([0, 13, 14, 30, np.nan]))
    assert out.iloc[:4].tolist() == [0, 0, 1, 1]
    assert pd.isna(out.iloc[4])


def test_sleep_category_boundaries():
    out = sleep_category(pd.Series([5, 6, 7, 9, 10]))
    short, recommended, long_ = SLEEP_LABELS
    assert out.tolist() == [short, short, recommended, recommended, long_]
