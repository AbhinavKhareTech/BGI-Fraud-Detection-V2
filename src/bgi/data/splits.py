"""Time-aware dataset splits.

In production fraud, you *never* use random splits — they leak future
information into training. We split chronologically.
"""
from __future__ import annotations

import pandas as pd


def time_aware_split(
    df: pd.DataFrame,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    time_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split of a sorted transaction dataframe.

    Returns (train, val, test). The test set is the most recent slice —
    matching the production setting where you score transactions that haven't
    happened yet.
    """
    if not (0 < val_fraction + test_fraction < 1):
        raise ValueError("val_fraction + test_fraction must be in (0, 1)")

    df_sorted = df.sort_values(time_col).reset_index(drop=True)
    n = len(df_sorted)
    n_test = int(n * test_fraction)
    n_val = int(n * val_fraction)
    n_train = n - n_val - n_test

    train = df_sorted.iloc[:n_train].reset_index(drop=True)
    val = df_sorted.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test = df_sorted.iloc[n_train + n_val :].reset_index(drop=True)
    return train, val, test
