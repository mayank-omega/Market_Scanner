"""
services/ingestion/context_fetcher.py
=======================================
Fetches macro/context instruments:
  • S&P 500  (^GSPC)
  • WTI Crude Oil futures  (CL=F)
  • USD/INR spot rate  (USDINR=X)
  • India VIX  (^INDIAVIX)
  • Nifty 50  (^NSEI)

These are fetched individually (not as NSE equities) because:
  • They use different Yahoo Finance ticker formats
  • Some are indices / forex (no volume, or unreliable volume)
  • They map to specific AssetClass enums
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import List

import pandas as pd
import yfinance as yf

from swing_scanner.config.settings import AppConfig
from swing_scanner.core.models import AssetClass, RawTickerData
from swing_scanner.services.ingestion.base_fetcher import BaseFetcher


# Per-ticker asset class mapping (populated from SymbolConfig symbols)
_ASSET_CLASS_MAP: dict[str, AssetClass] = {
    "^GSPC":     AssetClass.US_INDEX,
    "CL=F":      AssetClass.COMMODITY,
    "USDINR=X":  AssetClass.FOREX,
    "^INDIAVIX": AssetClass.VOLATILITY,
    "^NSEI":     AssetClass.NSE_INDEX,
}


class ContextFetcher(BaseFetcher):
    """
    Downloads macro/contextual instruments used as features in the
    swing prediction model.

    Returns close price (and where available: open, high, low, volume)
    for each instrument, normalised to a flat tz-naive DatetimeIndex.
    """

    def __init__(self, config: AppConfig) -> None:
        super().__init__(config)
        lookback = config.ingestion.default_lookback_days
        self._start_date = (
            datetime.utcnow() - timedelta(days=lookback)
        ).strftime("%Y-%m-%d")
        self._end_date = datetime.utcnow().strftime("%Y-%m-%d")

    # ------------------------------------------------------------------
    # BaseFetcher contract
    # ------------------------------------------------------------------

    def _fetch_one(self, ticker: str) -> pd.DataFrame:
        """Download a single context ticker via yfinance."""
        raw: pd.DataFrame = yf.download(
            ticker,
            start=self._start_date,
            end=self._end_date,
            auto_adjust=True,
            progress=False,
            threads=False,
        )

        if raw.empty:
            raise ValueError(f"yfinance returned empty result for context ticker '{ticker}'")

        return self._normalise(ticker, raw)

    def _resolve_canonical_name(self, ticker: str) -> str:
        return self._config.symbols.CONTEXT_TICKER_MAP.get(
            ticker, ticker.lower().replace("^", "").replace("=x", "")
        )

    def _resolve_asset_class(self, ticker: str) -> AssetClass:
        return _ASSET_CLASS_MAP.get(ticker, AssetClass.US_INDEX)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _normalise(self, ticker: str, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardise a context ticker DataFrame.

        For forex / vol instruments that lack volume we still include
        the OHLC columns; volume will be filled with NaN and dropped
        later during cleaning if all values are null.
        """
        # Flatten MultiIndex if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0].lower() for col in df.columns]
        else:
            df.columns = [c.lower() for c in df.columns]

        # Rename 'adj close' → 'close' if present
        if "adj close" in df.columns and "close" not in df.columns:
            df = df.rename(columns={"adj close": "close"})

        # Keep only available OHLCV columns
        keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
        df = df[keep].copy()

        # Strip timezone
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        df.index = pd.to_datetime(df.index)
        df.index.name = "date"

        self._logger.debug(
            "Context ticker '%s' normalised — %d rows, columns: %s",
            ticker,
            len(df),
            list(df.columns),
        )
        return df

    # ------------------------------------------------------------------
    # Convenience: fetch all configured context tickers at once
    # ------------------------------------------------------------------

    def fetch_all_context(self) -> List[RawTickerData]:
        """Fetch every configured context instrument."""
        symbols = self._config.symbols
        tickers: List[str] = [
            symbols.SP500,
            symbols.CRUDE_OIL,
            symbols.USDINR,
            symbols.INDIA_VIX,
            symbols.NIFTY50,
        ]
        self._logger.info("Fetching %d context instruments…", len(tickers))
        results = self.fetch(tickers)

        ok = sum(1 for r in results if not r.is_empty)
        self._logger.info(
            "Context fetch complete — %d/%d successful", ok, len(tickers)
        )
        return results
