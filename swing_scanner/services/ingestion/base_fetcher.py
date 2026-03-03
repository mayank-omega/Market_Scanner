"""
services/ingestion/base_fetcher.py
===================================
Abstract base class that all data-source fetchers must implement.

Design principles:
  • Dependency injection of AppConfig — no global state in services
  • Retry logic lives here so sub-classes don't repeat it
  • Sub-classes only implement ``_fetch_one(ticker)`` — the template method
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import List

import pandas as pd

from swing_scanner.config.settings import AppConfig
from swing_scanner.core.exceptions import TickerFetchError
from swing_scanner.core.models import RawTickerData
from swing_scanner.utils.logger import get_logger


class BaseFetcher(ABC):
    """
    Template for all ticker-fetching services.

    Subclasses must implement:
        ``_fetch_one(ticker: str) -> pd.DataFrame``

    The base class handles:
        • retry / back-off
        • empty-result detection
        • logging
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._ingestion_cfg = config.ingestion
        self._logger = get_logger(self.__class__.__name__)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fetch(self, tickers: List[str]) -> List[RawTickerData]:
        """
        Fetch all tickers, returning one ``RawTickerData`` per ticker.
        Failed tickers are returned with ``errors`` populated and an
        empty DataFrame — the pipeline decides what to do with them.
        """
        results: List[RawTickerData] = []
        for ticker in tickers:
            raw = self._fetch_with_retry(ticker)
            results.append(raw)
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fetch_with_retry(self, ticker: str) -> RawTickerData:
        """Wrap ``_fetch_one`` with exponential back-off retry."""
        max_attempts = self._ingestion_cfg.max_retries
        backoff = self._ingestion_cfg.retry_backoff_base
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                self._logger.debug(
                    "Fetching '%s' (attempt %d/%d)", ticker, attempt, max_attempts
                )
                df = self._fetch_one(ticker)

                if df is None or df.empty:
                    raise TickerFetchError(ticker, "Empty DataFrame returned")

                self._logger.debug(
                    "'%s' fetched successfully — %d rows", ticker, len(df)
                )
                return self._wrap_result(ticker, df)

            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                wait = backoff * attempt
                self._logger.warning(
                    "Attempt %d for '%s' failed: %s. Retrying in %.1fs…",
                    attempt,
                    ticker,
                    exc,
                    wait,
                )
                if attempt < max_attempts:
                    time.sleep(wait)

        # All retries exhausted
        error_msg = str(last_exc) if last_exc else "Unknown error"
        self._logger.error(
            "All %d attempts failed for '%s': %s", max_attempts, ticker, error_msg
        )
        return self._wrap_result(ticker, pd.DataFrame(), errors=[error_msg])

    def _wrap_result(
        self,
        ticker: str,
        df: pd.DataFrame,
        errors: List[str] | None = None,
    ) -> RawTickerData:
        """
        Package a raw DataFrame into a ``RawTickerData`` DTO.
        Sub-classes can override to add asset_class / canonical_name logic.
        """
        return RawTickerData(
            ticker=ticker,
            canonical_name=self._resolve_canonical_name(ticker),
            asset_class=self._resolve_asset_class(ticker),
            df=df,
            errors=errors or [],
        )

    # ------------------------------------------------------------------
    # Sub-class contract
    # ------------------------------------------------------------------

    @abstractmethod
    def _fetch_one(self, ticker: str) -> pd.DataFrame:
        """
        Fetch raw OHLCV data for a single ticker.
        Must return a DataFrame with at minimum an 'Open','High','Low',
        'Close','Volume' column set.  Should raise on any error.
        """
        ...

    @abstractmethod
    def _resolve_canonical_name(self, ticker: str) -> str:
        """Map a Yahoo Finance ticker to a clean snake_case column prefix."""
        ...

    @abstractmethod
    def _resolve_asset_class(self, ticker: str) -> "AssetClass":  # noqa: F821
        """Return the ``AssetClass`` enum for the given ticker."""
        ...
