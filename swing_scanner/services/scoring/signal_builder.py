"""
services/scoring/signal_builder.py
===================================
Bridges Layer 4 (ML predictions) and the Confidence & Risk Engine.

Given a ``SwingPrediction`` from ``ModelPredictor`` and the feature DataFrame
from ``FeatureBuilder``, this module extracts the per-symbol feature scores
needed by ``ConfidenceEngine`` and returns a ready-to-score ``SignalInput``.

Usage::

    from swing_scanner.services.scoring.signal_builder import build_signal_input

    signal = build_signal_input(
        prediction = predictor_result,   # SwingPrediction
        feature_df = feature_df,         # from FeatureBuilder
    )
    result = ConfidenceEngine().score(signal)
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from swing_scanner.core.ml_models import SwingPrediction
from swing_scanner.services.scoring.confidence_engine import SignalInput

logger = logging.getLogger(__name__)

# Default fallback values when a feature column is absent.
# These are intentionally neutral so missing features don't
# silently push scores in either direction.
_DEFAULT_VOLATILITY  = 0.50
_DEFAULT_TREND       = 0.50
_DEFAULT_GLOBAL_BIAS = 0.00


def build_signal_input(
    prediction: SwingPrediction,
    feature_df: pd.DataFrame,
    volatility_col_suffix:  str = "_volatility_score",
    trend_col_suffix:       str = "_trend_strength",
    global_bias_col:        str = "global_market_bias",
) -> SignalInput:
    """Build a ``SignalInput`` from a ``SwingPrediction`` + feature DataFrame.

    Parameters
    ----------
    prediction:
        Output from ``ModelPredictor.predict()``.
    feature_df:
        The enriched DataFrame from ``FeatureBuilder.build()``.
        Must have a DatetimeIndex sorted ascending.
    volatility_col_suffix:
        Suffix appended to the symbol name to locate the volatility score column.
    trend_col_suffix:
        Suffix appended to the symbol name to locate the trend strength column.
    global_bias_col:
        Column name for the global market bias score (shared across symbols).

    Returns
    -------
    SignalInput
        Ready to pass to ``ConfidenceEngine.score()``.
    """
    sym = prediction.symbol  # already sanitised (lower-case, no .NS)

    def _latest(col: str, default: float) -> float:
        """Return the most recent non-NaN value from *col*, else *default*."""
        if col not in feature_df.columns:
            logger.warning(
                "Column '%s' not found for symbol '%s' — using default %.2f",
                col, sym, default,
            )
            return default
        series = feature_df[col].dropna()
        if series.empty:
            logger.warning(
                "Column '%s' is all-NaN for symbol '%s' — using default %.2f",
                col, sym, default,
            )
            return default
        return float(series.iloc[-1])

    volatility  = _latest(f"{sym}{volatility_col_suffix}",  _DEFAULT_VOLATILITY)
    trend       = _latest(f"{sym}{trend_col_suffix}",       _DEFAULT_TREND)
    global_bias = _latest(global_bias_col,                  _DEFAULT_GLOBAL_BIAS)

    # Clamp to valid ranges (defensive — feature values should already be normalised)
    volatility  = max(0.0, min(1.0, volatility))
    trend       = max(0.0, min(1.0, trend))
    global_bias = max(-1.0, min(1.0, global_bias))

    return SignalInput(
        symbol           = sym.upper(),
        bullish_prob     = prediction.bullish_probability,
        bearish_prob     = prediction.bearish_probability,
        volatility_score = volatility,
        trend_strength   = trend,
        global_bias      = global_bias,
    )
