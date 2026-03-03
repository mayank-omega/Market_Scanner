"""
services/features/technical_indicators.py
==========================================
Pure-function library of technical indicators.

Design rules:
  • Every function accepts a pandas Series (or DataFrame where needed)
    and returns a Series — no side effects, no class state.
  • Every function is NaN-safe: it returns NaN for rows where there is
    insufficient history rather than raising or silently returning wrong values.
  • Parameter defaults are never hardcoded here — callers pass them in
    explicitly from FeatureConfig.
  • No logging inside these functions — they are pure transformations.
    The FeatureBuilder class handles logging around them.

Indicators implemented:
  rsi()              — Relative Strength Index
  macd()             — MACD line, signal line, histogram
  atr()              — Average True Range
  momentum()         — n-day price momentum (return %)
  volume_spike()     — Today's volume vs rolling average ratio
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Tuple


# ---------------------------------------------------------------------------
# RSI  — Relative Strength Index
# ---------------------------------------------------------------------------

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Compute RSI using Wilder's smoothed moving average (industry standard).

    Formula:
        RS  = Avg Gain / Avg Loss  (over `period` bars)
        RSI = 100 - (100 / (1 + RS))

    Returns:
        Series of RSI values in [0, 100], named 'rsi_{period}'.
        First `period` rows will be NaN.
    """
    if len(close) < period + 1:
        return pd.Series(np.nan, index=close.index, name=f"rsi_{period}")

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Wilder smoothing = EWM with alpha = 1/period, adjust=False
    alpha = 1.0 / period
    avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_series = 100.0 - (100.0 / (1.0 + rs))
    rsi_series.name = f"rsi_{period}"
    return rsi_series


# ---------------------------------------------------------------------------
# MACD  — Moving Average Convergence Divergence
# ---------------------------------------------------------------------------

def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Compute MACD line, signal line, and histogram.

    Formula:
        MACD line   = EMA(fast) - EMA(slow)
        Signal line = EMA(MACD line, signal)
        Histogram   = MACD line - Signal line

    Returns:
        Tuple of (macd_line, signal_line, histogram) — each a named Series.
        First `slow - 1` rows of macd_line will be NaN.
        First `slow + signal - 2` rows of signal_line will be NaN.
    """
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()

    macd_line = ema_fast - ema_slow
    macd_line.name = f"macd_{fast}_{slow}"

    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    signal_line.name = f"macd_signal_{signal}"

    histogram = macd_line - signal_line
    histogram.name = f"macd_hist_{fast}_{slow}_{signal}"

    return macd_line, signal_line, histogram


# ---------------------------------------------------------------------------
# ATR  — Average True Range
# ---------------------------------------------------------------------------

def atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """
    Compute Average True Range using Wilder's smoothing.

    True Range = max(
        high - low,
        |high - prev_close|,
        |low  - prev_close|
    )
    ATR = Wilder EWM of True Range over `period` bars.

    Returns:
        Series of ATR values, named 'atr_{period}'.
        First row is NaN (no prev_close); first `period` rows are warm-up.
    """
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low  - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    alpha = 1.0 / period
    atr_series = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    atr_series.name = f"atr_{period}"
    return atr_series


# ---------------------------------------------------------------------------
# Momentum  — n-day price return
# ---------------------------------------------------------------------------

def momentum(close: pd.Series, period: int = 3) -> pd.Series:
    """
    Compute n-day price momentum as a simple percentage return.

    Formula:
        momentum_n = (close_t / close_{t-n} - 1) * 100

    Returns:
        Series of % returns, named 'momentum_{period}d'.
        First `period` rows will be NaN.
    """
    mom = close.pct_change(periods=period) * 100.0
    mom.name = f"momentum_{period}d"
    return mom


# ---------------------------------------------------------------------------
# Volume Spike Ratio
# ---------------------------------------------------------------------------

def volume_spike(volume: pd.Series, window: int = 20) -> pd.Series:
    """
    Compute the ratio of today's volume to the rolling average volume.

    Formula:
        spike_ratio = volume_t / rolling_mean(volume, window)

    A ratio > 2.0 means today's volume is twice the recent average —
    a signal of unusual market activity (breakout, news event etc.)

    Returns:
        Series of ratios (dimensionless), named 'volume_spike_{window}'.
        First `window - 1` rows will be NaN.
        Rows where rolling mean is zero are set to NaN.
    """
    rolling_avg = volume.rolling(window=window, min_periods=window).mean()
    spike = volume / rolling_avg.replace(0, np.nan)
    spike.name = f"volume_spike_{window}"
    return spike
