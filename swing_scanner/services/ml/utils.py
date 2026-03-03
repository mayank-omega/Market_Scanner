"""Utility helpers for the ML layer."""
from __future__ import annotations

import re
from typing import List

import pandas as pd


def extract_feature_columns(df: pd.DataFrame, symbol: str, drop_fragments: tuple) -> List[str]:
    """Return feature column names for *symbol* from *df*.

    Rules
    -----
    * Keep only columns that start with ``{symbol}_`` **or** that are
      macro/global columns (do not start with any equity ticker prefix but are
      present for all symbols, e.g. ``sp500_daily_return``, ``india_vix_zscore``).
    * Drop columns whose *full name* contains any of ``drop_fragments``.
    * Drop the target column if it happens to exist in the DataFrame.

    Parameters
    ----------
    df:
        The unified feature DataFrame produced by ``FeatureBuilder.build()``.
    symbol:
        Lower-cased symbol prefix, e.g. ``"reliance"``.
    drop_fragments:
        Tuple of column-name substrings that should always be excluded.
    """
    symbol_prefix = f"{symbol}_"
    equity_pattern = re.compile(r"^[a-z0-9]+_[a-z]")  # looks like ticker_something

    feature_cols: List[str] = []
    for col in df.columns:
        col_lower = col.lower()

        # Skip target column
        if col_lower == "target":
            continue

        # Skip columns matching drop fragments
        if any(frag.lower() in col_lower for frag in drop_fragments):
            continue

        # Include symbol-specific columns
        if col_lower.startswith(symbol_prefix):
            feature_cols.append(col)
            continue

        # Include macro / global columns (don't start with any equity prefix)
        if not equity_pattern.match(col_lower):
            feature_cols.append(col)

    return feature_cols


def build_target(df: pd.DataFrame, close_col: str, forward_days: int = 3) -> pd.Series:
    """Create a binary target: 1 if price rises over the next *forward_days* bars.

    The last ``forward_days`` rows will be NaN and must be dropped.

    Parameters
    ----------
    df:
        DataFrame containing at least *close_col*.
    close_col:
        Name of the close-price column.
    forward_days:
        Look-ahead horizon.
    """
    future_close = df[close_col].shift(-forward_days)
    target = (future_close > df[close_col]).astype(float)
    target[future_close.isna()] = float("nan")
    return target


def sanitise_symbol(symbol: str) -> str:
    """Lower-case and strip the NSE suffix (e.g. ``.NS``)."""
    return symbol.lower().replace(".ns", "").replace(" ", "_").replace("-", "_")
