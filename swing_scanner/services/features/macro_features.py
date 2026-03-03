"""
services/features/macro_features.py
=====================================
Pure-function library for macro / contextual features.

These features describe the global market environment on each trading day
and give the ML model important context beyond what the stock's own price
history can tell it.

Features implemented:
  daily_return()      — 1-day % return for any price series
  vix_zscore()        — India VIX normalised as a rolling z-score
  global_market_bias()— Composite score combining S&P, crude, USDINR signals
  volatility_score()  — Composite score from VIX + ATR regime
  trend_strength()    — EMA crossover + momentum composite per symbol
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Daily Return  — generic 1-day % change
# ---------------------------------------------------------------------------

def daily_return(price: pd.Series, name: str) -> pd.Series:
    """
    Compute the 1-day percentage return for any price series.

    Formula:
        return_t = (price_t / price_{t-1} - 1) * 100

    Parameters:
        price : Any close / price series
        name  : Prefix for the output column (e.g. 'sp500', 'crude_oil')

    Returns:
        Series named '{name}_daily_return'. First row is NaN.
    """
    ret = price.pct_change(periods=1) * 100.0
    ret.name = f"{name}_daily_return"
    return ret


# ---------------------------------------------------------------------------
# VIX Normalised Score  — rolling z-score
# ---------------------------------------------------------------------------

def vix_zscore(vix_close: pd.Series, window: int = 252) -> pd.Series:
    """
    Normalise India VIX as a rolling z-score over a 1-year window.

    Formula:
        z = (VIX_t - rolling_mean) / rolling_std

    A z-score of +2 means the current VIX is 2 standard deviations
    above its recent average — significantly elevated fear.

    Returns:
        Series named 'india_vix_zscore'. First `window - 1` rows are NaN.
        Rows where rolling_std is zero are set to NaN.
    """
    roll_mean = vix_close.rolling(window=window, min_periods=30).mean()
    roll_std  = vix_close.rolling(window=window, min_periods=30).std()
    z = (vix_close - roll_mean) / roll_std.replace(0, np.nan)
    z.name = "india_vix_zscore"
    return z


# ---------------------------------------------------------------------------
# Global Market Bias Score  — composite macro signal  [-1, +1]
# ---------------------------------------------------------------------------

def global_market_bias(
    sp500_return: pd.Series,
    crude_return: pd.Series,
    usdinr_return: pd.Series,
) -> pd.Series:
    """
    Combine S&P 500, crude oil, and USD/INR daily returns into a single
    directional bias score that ranges from -1 (bearish) to +1 (bullish).

    Logic:
        S&P  positive  → +ve for Indian markets (global risk-on)
        Crude positive → -ve for Indian markets (import cost pressure)
        USDINR  rise   → -ve for Indian markets (FII outflows)

    Each component is sign-normalised to [-1, +1] using tanh so extreme
    moves don't dominate the composite.

    Formula:
        sp_signal    = tanh(sp500_return   / 1.0)   weight = 0.5
        crude_signal = tanh(crude_return   / 2.0)   weight = 0.3  (inverted)
        fx_signal    = tanh(usdinr_return  / 0.5)   weight = 0.2  (inverted)
        bias = 0.5*sp_signal - 0.3*crude_signal - 0.2*fx_signal

    Returns:
        Series named 'global_market_bias', values in approximately [-1, +1].
    """
    sp_signal    =  np.tanh(sp500_return  / 1.0)
    crude_signal = -np.tanh(crude_return  / 2.0)   # inverted — crude up = bad for India
    fx_signal    = -np.tanh(usdinr_return / 0.5)   # inverted — rupee weakening = bad

    bias = (0.5 * sp_signal) + (0.3 * crude_signal) + (0.2 * fx_signal)
    bias.name = "global_market_bias"
    return bias


# ---------------------------------------------------------------------------
# Volatility Score  — composite volatility regime  [0, 1]
# ---------------------------------------------------------------------------

def volatility_score(
    vix_zscore_series: pd.Series,
    atr_series: pd.Series,
    close_series: pd.Series,
) -> pd.Series:
    """
    Combine VIX z-score and ATR (normalised by price) into a single
    volatility regime score ranging from 0 (calm) to 1 (extreme).

    Formula:
        atr_pct         = ATR / close * 100            (ATR as % of price)
        atr_normalised  = sigmoid(atr_pct - 2.0)       (centred at 2% daily range)
        vix_normalised  = sigmoid(vix_zscore)
        score = 0.6 * vix_normalised + 0.4 * atr_normalised

    Returns:
        Series named 'volatility_score', values in (0, 1).
    """
    def _sigmoid(x: pd.Series) -> pd.Series:
        return 1.0 / (1.0 + np.exp(-x))

    atr_pct        = (atr_series / close_series.replace(0, np.nan)) * 100.0
    atr_normalised = _sigmoid(atr_pct - 2.0)
    vix_normalised = _sigmoid(vix_zscore_series)

    score = 0.6 * vix_normalised + 0.4 * atr_normalised
    score.name = "volatility_score"
    return score


# ---------------------------------------------------------------------------
# Trend Strength Score  — EMA crossover + momentum composite  [-1, +1]
# ---------------------------------------------------------------------------

def trend_strength(
    close: pd.Series,
    fast_period: int = 10,
    slow_period: int = 30,
) -> pd.Series:
    """
    Measure the strength and direction of price trend for a single symbol.

    Components:
        1. EMA crossover signal: (EMA_fast - EMA_slow) / EMA_slow
           Positive = price above slow EMA = uptrend
        2. 5-day momentum normalised by recent volatility (Sharpe-like)

    Formula:
        ema_signal  = tanh((ema_fast - ema_slow) / ema_slow * 100)
        vol         = rolling std of 5-day returns (20-day window)
        sharpe_like = 5d_return / (vol + 1e-8)
        mom_signal  = tanh(sharpe_like / 2)
        strength    = 0.6 * ema_signal + 0.4 * mom_signal

    Returns:
        Series named 'trend_strength', values in approximately [-1, +1].
        Positive = bullish trend, Negative = bearish trend.
    """
    ema_fast = close.ewm(span=fast_period, adjust=False, min_periods=fast_period).mean()
    ema_slow = close.ewm(span=slow_period, adjust=False, min_periods=slow_period).mean()

    ema_signal = np.tanh(
        ((ema_fast - ema_slow) / ema_slow.replace(0, np.nan)) * 100.0
    )

    ret_5d = close.pct_change(5) * 100.0
    vol_5d = ret_5d.rolling(window=20, min_periods=10).std()
    sharpe_like = ret_5d / (vol_5d + 1e-8)
    mom_signal = np.tanh(sharpe_like / 2.0)

    strength = 0.6 * ema_signal + 0.4 * mom_signal
    strength.name = "trend_strength"
    return strength
