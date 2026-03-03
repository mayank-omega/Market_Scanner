"""
services/ingestion/equity_fetcher.py
=====================================
Fetches NSE equity OHLCV data from Yahoo Finance using the yfinance library.

Responsibilities:
  • Download daily bars for a configurable list of NSE tickers (.NS suffix)
  • Normalise MultiIndex columns returned by yf.download() bulk mode
  • Return one RawTickerData per symbol via the BaseFetcher contract
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, List

import pandas as pd
import yfinance as yf

from swing_scanner.config.settings import AppConfig
from swing_scanner.core.models import AssetClass, RawTickerData
from swing_scanner.services.ingestion.base_fetcher import BaseFetcher


# Standard OHLCV columns we care about (lowercase)
_OHLCV_COLS = ["open", "high", "low", "close", "volume"]


class EquityFetcher(BaseFetcher):
    """
    Fetches NSE stock OHLCV data for a list of tickers from Yahoo Finance.

    Supports both single-ticker and batch download for efficiency.
    yfinance's batch download returns a MultiIndex DataFrame which is
    unpacked here into individual per-symbol DataFrames.
    """

    def __init__(self, config: AppConfig) -> None:
        super().__init__(config)
        self._lookback_days = config.ingestion.default_lookback_days
        self._batch_size = config.ingestion.yf_batch_size
        self._start_date = (
            datetime.utcnow() - timedelta(days=self._lookback_days)
        ).strftime("%Y-%m-%d")
        self._end_date = datetime.utcnow().strftime("%Y-%m-%d")

    # ------------------------------------------------------------------
    # Public — overrides fetch() for batch efficiency
    # ------------------------------------------------------------------

    def fetch(self, tickers: List[str]) -> List[RawTickerData]:
        """
        Download all tickers in configurable batch sizes, then delegate
        retry logic to the base class for any individual failures.
        """
        self._logger.info(
            "Starting equity fetch for %d tickers (%s → %s)",
            len(tickers),
            self._start_date,
            self._end_date,
        )

        # Attempt bulk download first (faster, fewer API round-trips)
        bulk_results: Dict[str, pd.DataFrame] = self._bulk_download(tickers)

        results: List[RawTickerData] = []
        for ticker in tickers:
            if ticker in bulk_results and not bulk_results[ticker].empty:
                results.append(
                    self._wrap_result(ticker, bulk_results[ticker])
                )
                self._logger.debug(
                    "'%s' bulk-fetched — %d rows", ticker, len(bulk_results[ticker])
                )
            else:
                # Fall back to individual retry fetch
                self._logger.warning(
                    "'%s' missing from bulk download, falling back to individual fetch",
                    ticker,
                )
                results.append(self._fetch_with_retry(ticker))

        ok = sum(1 for r in results if not r.is_empty)
        self._logger.info(
            "Equity fetch complete — %d/%d symbols successful", ok, len(tickers)
        )
        return results

    # ------------------------------------------------------------------
    # BaseFetcher contract
    # ------------------------------------------------------------------

    def _fetch_one(self, ticker: str) -> pd.DataFrame:
        """Download a single ticker via yfinance."""
        raw = yf.download(
            ticker,
            start=self._start_date,
            end=self._end_date,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if raw.empty:
            raise ValueError(f"yfinance returned empty DataFrame for '{ticker}'")

        return self._normalise_single(raw)

    def _resolve_canonical_name(self, ticker: str) -> str:
        """
        Convert e.g. 'RELIANCE.NS' → 'reliance'
        Context tickers use the symbol map from SymbolConfig.
        """
        ctx_map = self._config.symbols.CONTEXT_TICKER_MAP
        if ticker in ctx_map:
            return ctx_map[ticker]
        # Strip exchange suffix and lowercase
        return ticker.replace(".NS", "").replace(".BO", "").lower()

    def _resolve_asset_class(self, ticker: str) -> AssetClass:
        if ticker.endswith(".NS") or ticker.endswith(".BO"):
            return AssetClass.NSE_EQUITY
        return AssetClass.NSE_EQUITY  # default for this fetcher

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _bulk_download(self, tickers: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Download all tickers in one yf.download() call (returns MultiIndex).
        Splits result back into per-ticker DataFrames.
        """
        results: Dict[str, pd.DataFrame] = {}

        for i in range(0, len(tickers), self._batch_size):
            batch = tickers[i : i + self._batch_size]
            self._logger.debug(
                "Downloading batch %d-%d: %s",
                i + 1,
                i + len(batch),
                batch,
            )
            try:
                raw = yf.download(
                    batch,
                    start=self._start_date,
                    end=self._end_date,
                    auto_adjust=True,
                    progress=False,
                    group_by="ticker",
                    threads=True,
                )

                if raw.empty:
                    self._logger.warning("Batch download returned empty for %s", batch)
                    continue

                # Single ticker: flat columns; multiple tickers: MultiIndex
                if len(batch) == 1:
                    results[batch[0]] = self._normalise_single(raw)
                else:
                    for ticker in batch:
                        try:
                            ticker_df = raw[ticker].copy()
                            results[ticker] = self._normalise_single(ticker_df)
                        except (KeyError, TypeError) as exc:
                            self._logger.warning(
                                "Could not extract '%s' from batch: %s", ticker, exc
                            )

            except Exception as exc:  # noqa: BLE001
                self._logger.error("Batch download failed: %s", exc)

        return results

    @staticmethod
    def _normalise_single(df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardise a single-ticker DataFrame:
          • Flatten any MultiIndex columns
          • Lowercase column names
          • Keep only OHLCV columns that exist
          • Ensure DatetimeIndex is tz-naive
        """
        # Flatten MultiIndex columns (e.g. ('Close', 'RELIANCE.NS') → 'close')
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0].lower() for col in df.columns]
        else:
            df.columns = [c.lower() for c in df.columns]

        # Keep only the columns we need
        available = [c for c in _OHLCV_COLS if c in df.columns]
        df = df[available].copy()

        # Strip timezone from index (we handle tz alignment centrally)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        # Ensure index is DatetimeIndex
        df.index = pd.to_datetime(df.index)
        df.index.name = "date"

        return df
