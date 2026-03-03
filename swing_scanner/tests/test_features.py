"""
tests/test_features.py
=======================
Unit tests for the Feature Engineering layer.

All tests use synthetic in-process data — no network calls, no file I/O.
Each test targets one specific behaviour, making failures easy to diagnose.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock
if "yfinance" not in sys.modules:
    sys.modules["yfinance"] = MagicMock()

import math
import unittest

import numpy as np
import pandas as pd

from swing_scanner.config.settings import AppConfig, FeatureConfig
from swing_scanner.core.exceptions import (
    FeatureColumnMissingError,
    FeatureEngineeringError,
    InsufficientHistoryError,
)
from swing_scanner.core.models import FeatureResult
from swing_scanner.services.features.macro_features import (
    daily_return,
    global_market_bias,
    trend_strength,
    vix_zscore,
    volatility_score,
)
from swing_scanner.services.features.technical_indicators import (
    atr,
    macd,
    momentum,
    rsi,
    volume_spike,
)
from swing_scanner.services.features.feature_builder import FeatureBuilder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_price_series(n: int = 200, start: str = "2023-01-01",
                       seed: int = 42) -> pd.Series:
    """Generate a realistic synthetic close price series."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, periods=n, freq="B")
    prices = 100 + rng.normal(0, 1, n).cumsum()
    prices = np.abs(prices) + 10      # keep positive
    return pd.Series(prices, index=idx, name="close")


def _make_ohlcv_df(n: int = 200, symbol: str = "reliance",
                   seed: int = 42) -> pd.DataFrame:
    """
    Build a unified DataFrame with one equity symbol + all context columns.
    Mimics the output of IngestionPipeline.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="B")

    close  = 100 + rng.normal(0, 1, n).cumsum() + 50
    high   = close + rng.uniform(0.5, 3.0, n)
    low    = close - rng.uniform(0.5, 3.0, n)
    volume = rng.integers(500_000, 5_000_000, n).astype(float)

    sp500    = 4000 + rng.normal(0, 10, n).cumsum()
    crude    = 80   + rng.normal(0, 1,  n).cumsum()
    usdinr   = 83   + rng.normal(0, 0.1, n).cumsum()
    vix      = 15   + rng.uniform(0, 5, n)
    nifty    = 18000 + rng.normal(0, 50, n).cumsum()

    df = pd.DataFrame({
        f"{symbol}_open":   close - 0.5,
        f"{symbol}_high":   high,
        f"{symbol}_low":    low,
        f"{symbol}_close":  close,
        f"{symbol}_volume": volume,
        "sp500_close":    sp500,
        "crude_oil_close": crude,
        "usdinr_close":   usdinr,
        "india_vix_close": vix,
        "nifty50_close":   nifty,
    }, index=idx)
    df.index.name = "date"
    return df


# ===========================================================================
# Technical Indicator Tests
# ===========================================================================

class TestRSI(unittest.TestCase):

    def setUp(self):
        self.close = _make_price_series(200)

    def test_rsi_range(self):
        """RSI must always be in [0, 100]."""
        result = rsi(self.close, period=14)
        valid = result.dropna()
        self.assertTrue((valid >= 0).all() and (valid <= 100).all(),
                        "RSI out of [0, 100] range")

    def test_rsi_nan_warmup(self):
        """First period rows should be NaN (Wilder warm-up)."""
        result = rsi(self.close, period=14)
        self.assertTrue(result.iloc[:14].isna().all())

    def test_rsi_correct_name(self):
        result = rsi(self.close, period=14)
        self.assertEqual(result.name, "rsi_14")

    def test_rsi_insufficient_data(self):
        """Too-short series should return all-NaN series, not raise."""
        short = self.close.iloc[:5]
        result = rsi(short, period=14)
        self.assertTrue(result.isna().all())

    def test_rsi_custom_period(self):
        result = rsi(self.close, period=7)
        self.assertEqual(result.name, "rsi_7")
        self.assertTrue(result.iloc[:7].isna().all())


class TestMACD(unittest.TestCase):

    def setUp(self):
        self.close = _make_price_series(300)

    def test_macd_returns_three_series(self):
        result = macd(self.close)
        self.assertEqual(len(result), 3)

    def test_macd_column_names(self):
        m_line, signal, hist = macd(self.close, fast=12, slow=26, signal=9)
        self.assertEqual(m_line.name, "macd_12_26")
        self.assertEqual(signal.name, "macd_signal_9")
        self.assertEqual(hist.name,   "macd_hist_12_26_9")

    def test_histogram_is_macd_minus_signal(self):
        m_line, signal, hist = macd(self.close)
        diff = (m_line - signal - hist).dropna().abs()
        self.assertTrue((diff < 1e-10).all(), "Histogram != MACD - Signal")

    def test_macd_nan_warmup(self):
        m_line, _, _ = macd(self.close, fast=12, slow=26)
        # First slow-1 values of macd_line should be NaN
        self.assertTrue(m_line.iloc[:25].isna().all())


class TestATR(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        idx = pd.date_range("2023-01-01", periods=200, freq="B")
        self.close  = pd.Series(100 + rng.normal(0,1,200).cumsum(), index=idx)
        self.high   = self.close + rng.uniform(0.5, 2, 200)
        self.low    = self.close - rng.uniform(0.5, 2, 200)

    def test_atr_non_negative(self):
        result = atr(self.high, self.low, self.close, period=14)
        valid = result.dropna()
        self.assertTrue((valid >= 0).all(), "ATR has negative values")

    def test_atr_name(self):
        result = atr(self.high, self.low, self.close, period=14)
        self.assertEqual(result.name, "atr_14")

    def test_atr_nan_warmup(self):
        result = atr(self.high, self.low, self.close, period=14)
        # First row has no prev_close, so is NaN
        self.assertTrue(pd.isna(result.iloc[0]))


class TestMomentum(unittest.TestCase):

    def setUp(self):
        self.close = _make_price_series(100)

    def test_momentum_3d_name(self):
        result = momentum(self.close, period=3)
        self.assertEqual(result.name, "momentum_3d")

    def test_momentum_5d_name(self):
        result = momentum(self.close, period=5)
        self.assertEqual(result.name, "momentum_5d")

    def test_momentum_nan_warmup(self):
        result = momentum(self.close, period=3)
        self.assertTrue(result.iloc[:3].isna().all())

    def test_momentum_correct_value(self):
        """Manual check: pct_change over 3 periods."""
        simple = pd.Series([100.0, 105.0, 110.0, 115.0, 120.0])
        result = momentum(simple, period=3)
        expected = (115.0 / 100.0 - 1) * 100
        self.assertAlmostEqual(result.iloc[3], expected, places=6)


class TestVolumeSpike(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(7)
        idx = pd.date_range("2023-01-01", periods=100, freq="B")
        self.volume = pd.Series(
            rng.integers(1_000_000, 5_000_000, 100).astype(float), index=idx
        )

    def test_volume_spike_name(self):
        result = volume_spike(self.volume, window=20)
        self.assertEqual(result.name, "volume_spike_20")

    def test_volume_spike_nan_warmup(self):
        result = volume_spike(self.volume, window=20)
        self.assertTrue(result.iloc[:19].isna().all())

    def test_volume_spike_positive(self):
        valid = volume_spike(self.volume, window=20).dropna()
        self.assertTrue((valid > 0).all())


# ===========================================================================
# Macro Feature Tests
# ===========================================================================

class TestDailyReturn(unittest.TestCase):

    def test_daily_return_name(self):
        price = _make_price_series(50)
        result = daily_return(price, name="sp500")
        self.assertEqual(result.name, "sp500_daily_return")

    def test_daily_return_first_nan(self):
        price = _make_price_series(50)
        result = daily_return(price, name="sp500")
        self.assertTrue(pd.isna(result.iloc[0]))

    def test_daily_return_correct_value(self):
        price = pd.Series([100.0, 110.0, 99.0])
        result = daily_return(price, name="test")
        self.assertAlmostEqual(result.iloc[1], 10.0, places=6)
        self.assertAlmostEqual(result.iloc[2], (99/110 - 1)*100, places=6)


class TestVixZscore(unittest.TestCase):

    def test_zscore_name(self):
        vix = _make_price_series(300, seed=5)
        result = vix_zscore(vix, window=252)
        self.assertEqual(result.name, "india_vix_zscore")

    def test_zscore_has_nans_in_warmup(self):
        vix = _make_price_series(100, seed=5)
        result = vix_zscore(vix, window=252)
        # with min_periods=30, first 29 should be NaN
        self.assertTrue(result.iloc[:29].isna().all())

    def test_zscore_is_numeric(self):
        vix = _make_price_series(300, seed=5)
        result = vix_zscore(vix, window=100)
        valid = result.dropna()
        self.assertTrue(np.isfinite(valid).all())


class TestGlobalMarketBias(unittest.TestCase):

    def setUp(self):
        n = 200
        rng = np.random.default_rng(99)
        idx = pd.date_range("2023-01-01", periods=n, freq="B")
        self.sp_ret  = pd.Series(rng.normal(0, 1, n), index=idx)
        self.crude   = pd.Series(rng.normal(0, 2, n), index=idx)
        self.usdinr  = pd.Series(rng.normal(0, 0.3, n), index=idx)

    def test_bias_name(self):
        result = global_market_bias(self.sp_ret, self.crude, self.usdinr)
        self.assertEqual(result.name, "global_market_bias")

    def test_bias_bounded(self):
        result = global_market_bias(self.sp_ret, self.crude, self.usdinr)
        self.assertTrue((result.dropna().abs() <= 1.01).all(),
                        "global_market_bias exceeds [-1, +1]")

    def test_bias_direction_sp500(self):
        """Strong positive S&P → positive bias (global risk-on)."""
        large_sp  = pd.Series([5.0, 5.0, 5.0])
        zero      = pd.Series([0.0, 0.0, 0.0])
        result    = global_market_bias(large_sp, zero, zero)
        self.assertTrue((result > 0).all())


class TestVolatilityScore(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(11)
        n = 200
        idx = pd.date_range("2023-01-01", periods=n, freq="B")
        self.vix_z = pd.Series(rng.normal(0, 1, n), index=idx)
        self.atr_s = pd.Series(rng.uniform(1, 5, n), index=idx)
        self.close = pd.Series(100 + rng.normal(0, 1, n).cumsum(), index=idx)

    def test_volatility_score_name(self):
        result = volatility_score(self.vix_z, self.atr_s, self.close)
        self.assertEqual(result.name, "volatility_score")

    def test_volatility_score_bounded(self):
        result = volatility_score(self.vix_z, self.atr_s, self.close).dropna()
        self.assertTrue(((result > 0) & (result < 1)).all(),
                        "volatility_score not in (0, 1)")


class TestTrendStrength(unittest.TestCase):

    def test_trend_strength_name(self):
        close = _make_price_series(200)
        result = trend_strength(close)
        self.assertEqual(result.name, "trend_strength")

    def test_trend_strength_bounded(self):
        close = _make_price_series(200)
        result = trend_strength(close).dropna()
        self.assertTrue((result.abs() <= 1.01).all(),
                        "trend_strength exceeds [-1, +1]")

    def test_trend_strength_uptrend(self):
        """Monotonically rising prices should produce positive trend strength."""
        n = 150
        idx = pd.date_range("2023-01-01", periods=n, freq="B")
        rising = pd.Series(np.linspace(100, 200, n), index=idx)
        result = trend_strength(rising, fast_period=10, slow_period=30).dropna()
        self.assertTrue((result > 0).all(), "Expected positive trend for rising prices")


# ===========================================================================
# FeatureBuilder Integration Tests
# ===========================================================================

class TestFeatureBuilder(unittest.TestCase):

    def setUp(self):
        self.config  = AppConfig()
        self.builder = FeatureBuilder(self.config)
        self.df      = _make_ohlcv_df(n=250, symbol="reliance")

    def test_build_returns_feature_result(self):
        result = self.builder.build(self.df)
        self.assertIsInstance(result, FeatureResult)

    def test_build_increases_column_count(self):
        result = self.builder.build(self.df)
        self.assertGreater(
            result.feature_df.shape[1], self.df.shape[1],
            "FeatureBuilder did not add any columns"
        )

    def test_build_preserves_row_count(self):
        result = self.builder.build(self.df)
        self.assertEqual(len(result.feature_df), len(self.df))

    def test_technical_features_present(self):
        result = self.builder.build(self.df)
        cols = result.feature_df.columns.tolist()
        expected_suffixes = [
            "rsi_14", "macd_12_26", "macd_signal_9", "macd_hist_12_26_9",
            "atr_14", "momentum_3d", "momentum_5d", "volume_spike_20",
        ]
        for suffix in expected_suffixes:
            full = f"reliance_{suffix}"
            self.assertIn(full, cols, f"Missing column: {full}")

    def test_macro_features_present(self):
        result = self.builder.build(self.df)
        cols = result.feature_df.columns.tolist()
        expected = [
            "sp500_daily_return", "crude_oil_daily_return",
            "usdinr_daily_return", "india_vix_daily_return",
            "india_vix_zscore", "global_market_bias",
        ]
        for col in expected:
            self.assertIn(col, cols, f"Missing macro column: {col}")

    def test_derived_scores_present(self):
        result = self.builder.build(self.df)
        cols = result.feature_df.columns.tolist()
        self.assertIn("reliance_volatility_score", cols)
        self.assertIn("reliance_trend_strength", cols)

    def test_symbols_processed_correct(self):
        result = self.builder.build(self.df)
        self.assertIn("reliance", result.symbols_processed)

    def test_features_added_list_populated(self):
        result = self.builder.build(self.df)
        self.assertGreater(len(result.features_added), 0)

    def test_build_raises_on_empty_df(self):
        with self.assertRaises(FeatureEngineeringError):
            self.builder.build(pd.DataFrame())

    def test_build_multi_symbol(self):
        """Two equity symbols should both get their own feature columns."""
        df2 = _make_ohlcv_df(n=250, symbol="tcs", seed=99)
        combined = pd.concat([self.df, df2], axis=1)
        # Drop duplicate context columns
        combined = combined.loc[:, ~combined.columns.duplicated()]
        result = self.builder.build(combined)
        cols = result.feature_df.columns.tolist()
        self.assertTrue(any(c.startswith("reliance_rsi") for c in cols))
        self.assertTrue(any(c.startswith("tcs_rsi") for c in cols))

    def test_index_unchanged(self):
        result = self.builder.build(self.df)
        pd.testing.assert_index_equal(result.feature_df.index, self.df.index)

    def test_original_ohlcv_cols_preserved(self):
        result = self.builder.build(self.df)
        for col in self.df.columns:
            self.assertIn(col, result.feature_df.columns,
                          f"Original column '{col}' was dropped")

    def test_no_inf_values_in_features(self):
        result = self.builder.build(self.df)
        feat_cols = result.features_added
        existing  = [c for c in feat_cols if c in result.feature_df.columns]
        has_inf   = np.isinf(result.feature_df[existing].select_dtypes("number")).any().any()
        self.assertFalse(has_inf, "Feature DataFrame contains Inf values")

    def test_summary_string(self):
        result = self.builder.build(self.df)
        summary = result.summary()
        self.assertIn("FeatureResult", summary)
        self.assertIn("rows=", summary)

    def test_missing_volume_does_not_crash(self):
        """If volume column is absent, builder should warn but not raise."""
        df_no_vol = self.df.drop(columns=["reliance_volume"])
        result = self.builder.build(df_no_vol)
        self.assertIsNotNone(result.feature_df)
        self.assertTrue(
            any("volume" in w for w in result.warnings),
            "Expected volume warning"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
