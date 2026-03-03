"""
services/ingestion/data_cleaner.py
====================================
Cleans and standardises individual RawTickerData DataFrames before merging.

Responsibilities:
  • Remove duplicate index entries (keep last)
  • Sort by date ascending
  • Convert index to tz-naive DatetimeIndex (IST reference)
  • Drop columns that exceed the max_missing_ratio threshold
  • Forward-fill small gaps (e.g. US / Indian holidays)
  • Drop rows where the 'close' column is entirely NaN
  • Prefix all columns with the canonical name (e.g. 'reliance_close')
  • Validate minimum row requirement
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from swing_scanner.config.settings import AppConfig
from swing_scanner.core.exceptions import DataQualityError, InsufficientDataError
from swing_scanner.core.models import RawTickerData
from swing_scanner.utils.logger import get_logger


class DataCleaner:
    """
    Stateless cleaning pipeline for a single ``RawTickerData`` object.

    Each public method is a pure transformation — input is not mutated.
    ``clean()`` orchestrates the full pipeline in the correct order.
    """

    def __init__(self, config: AppConfig) -> None:
        self._cfg = config.ingestion
        self._logger = get_logger(self.__class__.__name__)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def clean(self, raw: RawTickerData) -> Optional[pd.DataFrame]:
        """
        Run the full cleaning pipeline on a single ``RawTickerData``.

        Returns:
            A clean, prefixed DataFrame — or ``None`` if the ticker
            should be excluded (too many errors / insufficient data).

        Raises:
            DataQualityError: if critical quality checks fail.
        """
        ticker = raw.ticker
        self._logger.debug("Cleaning '%s'…", ticker)

        if raw.is_empty:
            self._logger.warning("'%s' has no data — skipping", ticker)
            return None

        df = raw.df.copy()

        # ── Step 1: Ensure DatetimeIndex ─────────────────────────────────────
        df = self._ensure_datetime_index(df, ticker)

        # ── Step 2: Remove duplicates ────────────────────────────────────────
        before = len(df)
        df = df[~df.index.duplicated(keep="last")]
        dropped = before - len(df)
        if dropped:
            self._logger.debug("'%s' — dropped %d duplicate rows", ticker, dropped)

        # ── Step 3: Sort chronologically ─────────────────────────────────────
        df = df.sort_index()

        # ── Step 4: Drop high-missing columns ────────────────────────────────
        df = self._drop_high_missing_columns(df, ticker)

        if df.empty or "close" not in df.columns:
            self._logger.warning(
                "'%s' has no usable 'close' column after cleaning — skipping", ticker
            )
            return None

        # ── Step 5: Forward-fill small gaps ──────────────────────────────────
        df = df.ffill(limit=self._cfg.ffill_limit)

        # ── Step 6: Drop rows with NaN close ─────────────────────────────────
        before = len(df)
        df = df.dropna(subset=["close"])
        dropped = before - len(df)
        if dropped:
            self._logger.debug(
                "'%s' — dropped %d rows with NaN close", ticker, dropped
            )

        # ── Step 7: Minimum row validation ───────────────────────────────────
        if len(df) < self._cfg.min_rows_required:
            raise InsufficientDataError(
                ticker, len(df), self._cfg.min_rows_required
            )

        # ── Step 8: Prefix columns with canonical name ───────────────────────
        prefix = raw.canonical_name
        df = df.rename(columns={col: f"{prefix}_{col}" for col in df.columns})

        self._logger.debug(
            "'%s' cleaned — %d rows, columns: %s",
            ticker,
            len(df),
            list(df.columns),
        )
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _ensure_datetime_index(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Convert index to tz-naive DatetimeIndex."""
        if not isinstance(df.index, pd.DatetimeIndex):
            try:
                df.index = pd.to_datetime(df.index)
            except Exception as exc:
                raise DataQualityError(
                    f"Cannot convert index to DatetimeIndex for '{ticker}': {exc}"
                ) from exc

        # Strip timezone — we align all series to IST dates in the merger
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        df.index.name = "date"
        return df

    def _drop_high_missing_columns(
        self, df: pd.DataFrame, ticker: str
    ) -> pd.DataFrame:
        """Drop columns where the fraction of NaN values exceeds the threshold."""
        missing_ratio = df.isna().mean()
        cols_to_drop = missing_ratio[
            missing_ratio > self._cfg.max_missing_ratio
        ].index.tolist()

        if cols_to_drop:
            self._logger.debug(
                "'%s' — dropping high-missing columns: %s", ticker, cols_to_drop
            )
            df = df.drop(columns=cols_to_drop)

        return df
