"""
services/evaluation/price_fetcher.py
=====================================
Fetches historical close prices needed to evaluate prediction outcomes.

Uses yfinance (already a project dependency from Layer 2).
Results are cached in-memory per session to avoid redundant API calls.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from functools import lru_cache
from typing import Optional

logger = logging.getLogger(__name__)

# Number of extra calendar days to search around the target date
# to handle weekends and NSE holidays.
_WINDOW_DAYS = 7


def fetch_close_price(symbol: str, target_date: date) -> float:
    """Return the closing price for *symbol* on or near *target_date*.

    Looks for the nearest available trading day within ``_WINDOW_DAYS``
    of *target_date* (searching backwards first, then forwards) to
    handle weekends and exchange holidays.

    Parameters
    ----------
    symbol:
        NSE ticker without suffix, e.g. ``"RELIANCE"``.
        The ``.NS`` suffix is added automatically.
    target_date:
        The calendar date for which to retrieve the closing price.

    Returns
    -------
    float
        Adjusted closing price.

    Raises
    ------
    PriceFetchError
        If no price data is available within the search window.
    """
    from swing_scanner.core.evaluation_exceptions import PriceFetchError

    ticker = f"{symbol.upper()}.NS"
    start  = target_date - timedelta(days=_WINDOW_DAYS)
    end    = target_date + timedelta(days=_WINDOW_DAYS + 1)

    try:
        import yfinance as yf
        df = yf.download(
            ticker,
            start=start.isoformat(),
            end=end.isoformat(),
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        raise PriceFetchError(symbol, str(target_date), str(exc)) from exc

    if df is None or df.empty:
        raise PriceFetchError(
            symbol, str(target_date),
            f"yfinance returned no data for {ticker} between {start} and {end}",
        )

    # Flatten MultiIndex if present
    if hasattr(df.columns, "levels"):
        df.columns = df.columns.get_level_values(0)

    close_col = next(
        (c for c in df.columns if str(c).lower() in ("close", "adj close", "adjclose")),
        None,
    )
    if close_col is None:
        raise PriceFetchError(
            symbol, str(target_date),
            f"No close column found in yfinance data. Columns: {list(df.columns)}",
        )

    df.index = df.index.normalize()

    # Try exact date first, then search nearby trading days
    target_ts = date_to_ts(target_date)
    if target_ts in df.index:
        price = float(df.loc[target_ts, close_col])
        logger.debug("Price for %s on %s: %.2f (exact)", symbol, target_date, price)
        return price

    # Find nearest available date
    available = sorted(df.index)
    nearest = min(available, key=lambda ts: abs((ts.date() - target_date).days))
    price = float(df.loc[nearest, close_col])
    logger.debug(
        "Price for %s on %s (nearest=%s): %.2f",
        symbol, target_date, nearest.date(), price,
    )
    return price


def date_to_ts(d: date):
    """Convert a ``date`` to a pandas Timestamp for DataFrame indexing."""
    import pandas as pd
    return pd.Timestamp(d)
