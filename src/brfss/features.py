"""Target definition and features with fixed, externally defined thresholds (no data leakage)."""
import pandas as pd

SLEEP_LABELS = ["Kratak (<7 h)", "Preporučen (7-9 h)", "Dug (>9 h)"]


def frequent_mental_distress(bad_days: pd.Series) -> pd.Series:
    """Target rizik_mz: 1 if 14+ bad mental-health days in the last 30 (CDC 'frequent mental distress').

    Missing input stays missing.
    """
    return (bad_days >= 14).astype("Int64").where(bad_days.notna())


def sleep_category(hours: pd.Series) -> pd.Series:
    """Short (<7 h), recommended (7-9 h) or long (>9 h) sleep, using the adult recommendation."""
    return pd.cut(hours, bins=[0, 6.5, 9.5, 24], labels=SLEEP_LABELS).astype("object")
