"""Recoding of BRFSS codebook values.

BRFSS stores special answers as codes: 7/77/777 = "don't know", 9/99/999 = "refused",
88/888 = "none". These helpers turn them into real values or missing values (NaN).
"""
import numpy as np
import pandas as pd


def fix_sas_artifacts(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """SAS XPT files sometimes load an exact 0 as 5.4e-79. Replace those with 0.

    Returns the fixed frame and the number of values that were changed.
    """
    df = df.copy()
    num = df.select_dtypes("number").columns
    tiny = df[num].abs().lt(1e-10) & df[num].ne(0)
    count = int(tiny.sum().sum())
    df[num] = df[num].mask(df[num].abs() < 1e-10, 0)
    return df, count


def days_30(s: pd.Series) -> pd.Series:
    """Questions about 'days in the last 30': 1-30 = days, 88 = none (0), 77/99 = missing."""
    s = s.replace({88: 0})
    return s.where(s.between(0, 30))


def yes_no(s: pd.Series, yes: int = 1, no: int = 2) -> pd.Series:
    """Map a yes/no question to 1/0; every other code becomes missing."""
    return s.map({yes: 1, no: 0})


def alcohol_days_per_30(s: pd.Series) -> pd.Series:
    """ALCDAY4: 101-107 = days per week, 201-230 = days in the last 30, 888 = no drinks.

    Everything is converted to 'days out of 30'; other codes become missing.
    """
    values = np.select(
        [s.between(101, 107), s.between(201, 230), s.eq(888)],
        [((s - 100) * 30 / 7).round(1), s - 200, 0],
        default=np.nan,
    )
    return pd.Series(values, index=s.index)
