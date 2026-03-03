"""
tests/test_ingestion.py
========================
Unit tests for the Data Ingestion Engine.

Tests use monkeypatching and synthetic DataFrames to avoid live network
calls — keeping the suite fast and deterministic in CI.
"""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from swing_scanner.config.settings import AppConfig, IngestionConfig, SymbolConfig
from swing_scanner.core.exceptions import DataQualityError, InsufficientDataError
from swing_scanner.core.models import AssetClass, RawTickerData
from swing_scanner.services.ingestion.data_cleaner import DataCleaner
from swing_scanner.services.ingestion.data_merger import DataMerger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ohlcv(n: int = 100, start: str = "2023-01-01") -> pd.DataFrame:
    """Generate a synthetic OHLCV DataFrame with n trading days."""
    idx = pd.date_range(start=start, periods=n, freq="B")  # business days
    rng = np.random.default_rng(42)
    close = 100 + rng.normal(0, 1, n).cumsum()
    df = pd.DataFrame(
        {
            "open":   close - rng.uniform(0, 1, n),
            "high":   close + rng.uniform(0, 2, n),
            "low":    close - rng.uniform(0, 2, n),
            "close":  close,
            "volume": rng.integers(100_000, 5_000_000, n).astype(float),
        },
        index=idx,
    )
    df.index.name = "date"
    return df


def _make_raw(
    ticker: str = "TEST.NS",
    canonical: str = "test",
    n: int = 100,
    empty: bool = False,
) -> RawTickerData:
    df = pd.DataFrame() if empty else _make_ohlcv(n)
    return RawTickerData(
        ticker=ticker,
        canonical_name=canonical,
        asset_class=AssetClass.NSE_EQUITY,
        df=df,
    )


# ---------------------------------------------------------------------------
# DataCleaner tests
# ---------------------------------------------------------------------------

class TestDataCleaner(unittest.TestCase):

    def setUp(self):
        self.config = AppConfig()
        self.cleaner = DataCleaner(self.config)

    def test_clean_returns_prefixed_columns(self):
        raw = _make_raw("RELIANCE.NS", "reliance")
        result = self.cleaner.clean(raw)
        self.assertIsNotNone(result)
        self.assertTrue(all(col.startswith("reliance_") for col in result.columns))

    def test_clean_empty_raw_returns_none(self):
        raw = _make_raw(empty=True)
        result = self.cleaner.clean(raw)
        self.assertIsNone(result)

    def test_clean_strips_timezone(self):
        df = _make_ohlcv()
        df.index = df.index.tz_localize("Asia/Kolkata")
        raw = RawTickerData(
            ticker="TZ.NS", canonical_name="tz_test",
            asset_class=AssetClass.NSE_EQUITY, df=df
        )
        result = self.cleaner.clean(raw)
        self.assertIsNotNone(result)
        self.assertIsNone(result.index.tz)

    def test_clean_removes_duplicate_dates(self):
        df = _make_ohlcv(50)
        # Duplicate the last 5 rows
        df = pd.concat([df, df.tail(5)])
        raw = RawTickerData(
            ticker="DUP.NS", canonical_name="dup",
            asset_class=AssetClass.NSE_EQUITY, df=df
        )
        result = self.cleaner.clean(raw)
        self.assertIsNotNone(result)
        self.assertFalse(result.index.duplicated().any())

    def test_clean_raises_insufficient_data(self):
        raw = _make_raw(n=5)  # way below min_rows_required=50
        with self.assertRaises(InsufficientDataError):
            self.cleaner.clean(raw)

    def test_clean_drops_high_missing_column(self):
        df = _make_ohlcv(100)
        # Make volume 90% NaN — should be dropped (threshold is 30%)
        df["volume"] = np.nan
        raw = RawTickerData(
            ticker="NV.NS", canonical_name="nv",
            asset_class=AssetClass.NSE_EQUITY, df=df
        )
        result = self.cleaner.clean(raw)
        self.assertIsNotNone(result)
        self.assertNotIn("nv_volume", result.columns)

    def test_clean_forward_fills_small_gaps(self):
        df = _make_ohlcv(100)
        # Introduce 2-day NaN gap in the middle
        df.iloc[50:52, df.columns.get_loc("close")] = np.nan
        raw = RawTickerData(
            ticker="GAP.NS", canonical_name="gap",
            asset_class=AssetClass.NSE_EQUITY, df=df
        )
        result = self.cleaner.clean(raw)
        self.assertIsNotNone(result)
        # After ffill, those rows should be filled (not NaN)
        self.assertFalse(result["gap_close"].isna().any())


# ---------------------------------------------------------------------------
# DataMerger tests
# ---------------------------------------------------------------------------

class TestDataMerger(unittest.TestCase):

    def setUp(self):
        self.config = AppConfig()
        self.merger = DataMerger(self.config)
        self.cleaner = DataCleaner(self.config)

    def _get_clean(self, ticker, canonical, n=100):
        raw = _make_raw(ticker, canonical, n)
        return self.cleaner.clean(raw)

    def test_merge_produces_expected_columns(self):
        eq = {
            "reliance": self._get_clean("RELIANCE.NS", "reliance"),
            "tcs":      self._get_clean("TCS.NS",      "tcs"),
        }
        ctx = {
            "sp500": self._get_clean("^GSPC", "sp500"),
        }
        result = self.merger.merge(eq, ctx)
        self.assertFalse(result.empty)
        for prefix in ["reliance", "tcs", "sp500"]:
            self.assertTrue(
                any(col.startswith(prefix) for col in result.columns),
                f"Missing columns for '{prefix}'",
            )

    def test_merge_index_is_datetime(self):
        eq = {"reliance": self._get_clean("RELIANCE.NS", "reliance")}
        ctx = {"sp500": self._get_clean("^GSPC", "sp500")}
        result = self.merger.merge(eq, ctx)
        self.assertIsInstance(result.index, pd.DatetimeIndex)

    def test_merge_index_is_sorted(self):
        eq = {"reliance": self._get_clean("RELIANCE.NS", "reliance")}
        ctx = {}
        result = self.merger.merge(eq, ctx)
        self.assertTrue(result.index.is_monotonic_increasing)

    def test_merge_empty_raises(self):
        from swing_scanner.core.exceptions import DataAlignmentError
        with self.assertRaises(DataAlignmentError):
            self.merger.merge({}, {})

    def test_summarise_returns_expected_keys(self):
        eq = {"reliance": self._get_clean("RELIANCE.NS", "reliance")}
        ctx = {}
        df = self.merger.merge(eq, ctx)
        summary = DataMerger.summarise(df)
        for key in ["shape", "date_range", "columns", "missing_pct_top10"]:
            self.assertIn(key, summary)


# ---------------------------------------------------------------------------
# RawTickerData model tests
# ---------------------------------------------------------------------------

class TestRawTickerData(unittest.TestCase):

    def test_is_empty_true_for_empty_df(self):
        raw = _make_raw(empty=True)
        self.assertTrue(raw.is_empty)

    def test_is_empty_false_for_populated_df(self):
        raw = _make_raw()
        self.assertFalse(raw.is_empty)

    def test_row_count(self):
        raw = _make_raw(n=77)
        self.assertEqual(raw.row_count, 77)


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------

class TestConfig(unittest.TestCase):

    def test_default_config_instantiates(self):
        config = AppConfig()
        self.assertIsNotNone(config)
        self.assertIsInstance(config.symbols, SymbolConfig)
        self.assertIsInstance(config.ingestion, IngestionConfig)

    def test_nse_equities_list_not_empty(self):
        config = AppConfig()
        self.assertGreater(len(config.symbols.NSE_EQUITIES), 0)

    def test_context_ticker_map_contains_all_instruments(self):
        config = AppConfig()
        ctx_map = config.symbols.CONTEXT_TICKER_MAP
        for ticker in [
            config.symbols.SP500,
            config.symbols.CRUDE_OIL,
            config.symbols.USDINR,
            config.symbols.INDIA_VIX,
            config.symbols.NIFTY50,
        ]:
            self.assertIn(ticker, ctx_map, f"'{ticker}' missing from context map")


if __name__ == "__main__":
    unittest.main(verbosity=2)
