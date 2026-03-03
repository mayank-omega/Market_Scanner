"""
services/ingestion/pipeline.py
================================
Top-level orchestrator for the Data Ingestion Engine.

This is the single public entry-point for all layers above (feature
engineering, ML, API, etc.) to obtain clean, unified market data.

Usage::

    from swing_scanner.config.settings import AppConfig
    from swing_scanner.services.ingestion.pipeline import IngestionPipeline

    config = AppConfig()
    pipeline = IngestionPipeline(config)
    result = pipeline.run()

    df = result.unified_df          # Clean, wide DataFrame
    print(result.summary())         # Ingestion metadata
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from swing_scanner.config.settings import AppConfig
from swing_scanner.core.exceptions import (
    IngestionError,
    InsufficientDataError,
)
from swing_scanner.core.models import IngestionResult, RawTickerData
from swing_scanner.services.ingestion.context_fetcher import ContextFetcher
from swing_scanner.services.ingestion.data_cleaner import DataCleaner
from swing_scanner.services.ingestion.data_merger import DataMerger
from swing_scanner.services.ingestion.equity_fetcher import EquityFetcher
from swing_scanner.utils.logger import get_logger


class IngestionPipeline:
    """
    Orchestrates the full data ingestion workflow:

        Fetch (equity + context)
            → Clean (per-symbol)
                → Merge (unified aligned DataFrame)
                    → Return IngestionResult

    Designed to be called:
        • On-demand from the FastAPI layer
        • On a schedule (cron / APScheduler) for daily refreshes
        • In backtesting mode (pass custom date ranges)

    All sub-services are injected via ``AppConfig`` — no hidden globals.
    """

    def __init__(
        self,
        config: AppConfig,
        equity_tickers: Optional[List[str]] = None,
    ) -> None:
        """
        Parameters
        ----------
        config:
            Application-wide config object.
        equity_tickers:
            Override the default NSE equity universe.  Pass an explicit list
            to scan a custom watchlist instead of the full default set.
        """
        self._config = config
        self._equity_tickers = equity_tickers or list(config.symbols.NSE_EQUITIES)
        self._logger = get_logger(self.__class__.__name__)

        # Initialise sub-services
        self._equity_fetcher = EquityFetcher(config)
        self._context_fetcher = ContextFetcher(config)
        self._cleaner = DataCleaner(config)
        self._merger = DataMerger(config)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self) -> IngestionResult:
        """
        Execute the full ingestion pipeline and return a clean, unified
        ``IngestionResult`` containing the merged DataFrame and metadata.
        """
        self._logger.info(
            "=== IngestionPipeline starting — %d equities + context ===",
            len(self._equity_tickers),
        )

        symbols_fetched: List[str] = []
        symbols_failed: List[str] = []
        warnings: List[str] = []

        # ── Phase 1: Fetch ────────────────────────────────────────────────────
        equity_raw = self._fetch_equities(symbols_fetched, symbols_failed)
        context_raw = self._fetch_context(symbols_fetched, symbols_failed)

        # ── Phase 2: Clean ────────────────────────────────────────────────────
        equity_frames = self._clean_batch(equity_raw, symbols_failed, warnings)
        context_frames = self._clean_batch(context_raw, symbols_failed, warnings)

        # ── Phase 3: Merge ────────────────────────────────────────────────────
        unified_df = self._merge(equity_frames, context_frames, warnings)

        # ── Phase 4: Final validation ─────────────────────────────────────────
        self._validate_output(unified_df, warnings)

        result = IngestionResult(
            unified_df=unified_df,
            symbols_fetched=symbols_fetched,
            symbols_failed=symbols_failed,
            warnings=warnings,
            date_range_start=unified_df.index.min() if not unified_df.empty else None,
            date_range_end=unified_df.index.max() if not unified_df.empty else None,
        )

        self._logger.info("=== %s ===", result.summary())
        return result

    def get_unified_dataframe(self) -> pd.DataFrame:
        """
        Convenience wrapper — returns only the unified DataFrame.
        Suitable for direct use in feature engineering pipelines.
        """
        return self.run().unified_df

    # ------------------------------------------------------------------
    # Phase helpers
    # ------------------------------------------------------------------

    def _fetch_equities(
        self,
        fetched: List[str],
        failed: List[str],
    ) -> List[RawTickerData]:
        """Fetch NSE equity OHLCV data."""
        self._logger.info(
            "Phase 1a — Fetching %d NSE equities…", len(self._equity_tickers)
        )
        raw_list = self._equity_fetcher.fetch(self._equity_tickers)

        for raw in raw_list:
            if raw.is_empty:
                failed.append(raw.ticker)
            else:
                fetched.append(raw.ticker)

        return raw_list

    def _fetch_context(
        self,
        fetched: List[str],
        failed: List[str],
    ) -> List[RawTickerData]:
        """Fetch macro/context instruments."""
        self._logger.info("Phase 1b — Fetching context instruments…")
        raw_list = self._context_fetcher.fetch_all_context()

        for raw in raw_list:
            if raw.is_empty:
                failed.append(raw.ticker)
            else:
                fetched.append(raw.ticker)

        return raw_list

    def _clean_batch(
        self,
        raw_list: List[RawTickerData],
        failed: List[str],
        warnings: List[str],
    ) -> Dict[str, pd.DataFrame]:
        """
        Run DataCleaner on every RawTickerData.
        Returns a dict of {canonical_name: cleaned_df}.
        """
        clean_frames: Dict[str, pd.DataFrame] = {}

        for raw in raw_list:
            if raw.is_empty:
                continue
            try:
                cleaned = self._cleaner.clean(raw)
                if cleaned is not None and not cleaned.empty:
                    clean_frames[raw.canonical_name] = cleaned
                else:
                    msg = f"'{raw.ticker}' was empty after cleaning"
                    warnings.append(msg)
                    self._logger.warning(msg)
                    if raw.ticker not in failed:
                        failed.append(raw.ticker)

            except InsufficientDataError as exc:
                msg = f"Insufficient data for '{raw.ticker}': {exc}"
                warnings.append(msg)
                self._logger.warning(msg)
                if raw.ticker not in failed:
                    failed.append(raw.ticker)

            except Exception as exc:  # noqa: BLE001
                msg = f"Unexpected error cleaning '{raw.ticker}': {exc}"
                warnings.append(msg)
                self._logger.error(msg)
                if raw.ticker not in failed:
                    failed.append(raw.ticker)

        return clean_frames

    def _merge(
        self,
        equity_frames: Dict[str, pd.DataFrame],
        context_frames: Dict[str, pd.DataFrame],
        warnings: List[str],
    ) -> pd.DataFrame:
        """Run the DataMerger and handle errors gracefully."""
        if not equity_frames and not context_frames:
            msg = "No clean data available for merging — returning empty DataFrame"
            warnings.append(msg)
            self._logger.error(msg)
            return pd.DataFrame()

        try:
            return self._merger.merge(equity_frames, context_frames)
        except Exception as exc:
            msg = f"Merge failed: {exc}"
            warnings.append(msg)
            self._logger.error(msg)
            raise IngestionError(msg) from exc

    def _validate_output(
        self, df: pd.DataFrame, warnings: List[str]
    ) -> None:
        """Post-merge quality checks."""
        if df.empty:
            warnings.append("Unified DataFrame is empty after merging")
            return

        # Warn if overall missing rate is high
        overall_missing = df.isna().mean().mean()
        if overall_missing > 0.20:
            msg = (
                f"Unified DataFrame has {overall_missing:.1%} missing values overall"
                " — downstream feature engineering may be affected"
            )
            warnings.append(msg)
            self._logger.warning(msg)

        self._logger.info(
            "Output validation — rows: %d, cols: %d, missing: %.1f%%",
            len(df),
            len(df.columns),
            overall_missing * 100,
        )

        # Log a quick summary per instrument group
        summary = DataMerger.summarise(df)
        self._logger.debug("Merge summary: %s", summary)
