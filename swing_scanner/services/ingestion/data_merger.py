"""
services/ingestion/data_merger.py
===================================
Merges individually cleaned DataFrames into one unified DataFrame.

Key concerns:
  • Date alignment across markets with different trading calendars
    (NSE, NYSE, commodity / forex markets all have different holidays)
  • Timezone normalisation — all dates anchored to IST midnight
  • Choosing the correct join strategy (inner vs outer with forward-fill)
  • Producing a contiguous date spine based on NSE trading days
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from swing_scanner.config.settings import AppConfig
from swing_scanner.core.exceptions import DataAlignmentError
from swing_scanner.utils.logger import get_logger


class DataMerger:
    """
    Aligns and merges cleaned per-symbol DataFrames onto a shared date index.

    Strategy:
        1. Identify NSE trading days from the Nifty 50 close series
           (acts as the canonical date spine).
        2. Reindex every context DataFrame onto that spine.
        3. Forward-fill context data up to ``ffill_limit`` days to bridge
           US / global holidays that fall on NSE trading days.
        4. Concatenate all columns horizontally.
        5. Final NaN policy: drop rows where *all* NSE equity close
           values are NaN (i.e. non-trading days that slipped through).
    """

    def __init__(self, config: AppConfig) -> None:
        self._cfg = config.ingestion
        self._logger = get_logger(self.__class__.__name__)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def merge(
        self,
        equity_frames: Dict[str, pd.DataFrame],
        context_frames: Dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Parameters
        ----------
        equity_frames:
            Mapping of canonical_name → cleaned, prefixed DataFrame.
            e.g. {'reliance': df_with_reliance_close, ...}
        context_frames:
            Mapping of canonical_name → cleaned, prefixed DataFrame.
            e.g. {'sp500': df, 'india_vix': df, ...}

        Returns
        -------
        A single wide DataFrame indexed by date (tz-naive) with one
        column per (symbol, field) combination.
        """
        if not equity_frames and not context_frames:
            raise DataAlignmentError("No data available to merge")

        self._logger.info(
            "Merging %d equity + %d context frames…",
            len(equity_frames),
            len(context_frames),
        )

        # ── 1. Build date spine from Nifty or first available equity ─────────
        date_spine = self._build_date_spine(equity_frames, context_frames)
        self._logger.debug(
            "Date spine: %s → %s (%d days)",
            date_spine[0].date(),
            date_spine[-1].date(),
            len(date_spine),
        )

        # ── 2. Reindex all frames onto the shared spine ───────────────────────
        aligned_parts: List[pd.DataFrame] = []

        for name, df in {**equity_frames, **context_frames}.items():
            aligned = self._align_to_spine(df, date_spine, name)
            if aligned is not None:
                aligned_parts.append(aligned)

        if not aligned_parts:
            raise DataAlignmentError("All frames were empty after date alignment")

        # ── 3. Horizontal concat ──────────────────────────────────────────────
        unified = pd.concat(aligned_parts, axis=1)

        # ── 4. Remove rows with no NSE equity data at all ─────────────────────
        unified = self._drop_non_trading_rows(unified, equity_frames)

        self._logger.info(
            "Merge complete — shape: %s", unified.shape
        )
        return unified

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_date_spine(
        self,
        equity_frames: Dict[str, pd.DataFrame],
        context_frames: Dict[str, pd.DataFrame],
    ) -> pd.DatetimeIndex:
        """
        Use Nifty 50 if available, otherwise fall back to the union of all
        equity trading dates. This ensures the spine reflects actual NSE
        market open days.
        """
        # Prefer nifty50 as the authoritative NSE calendar
        if "nifty50" in context_frames:
            spine = context_frames["nifty50"].index
            if not spine.empty:
                return pd.DatetimeIndex(spine)

        # Fall back: union of all equity dates
        if equity_frames:
            all_dates = pd.DatetimeIndex([])
            for df in equity_frames.values():
                all_dates = all_dates.union(df.index)
            return all_dates.sort_values()

        # Last resort: union of context dates
        all_dates = pd.DatetimeIndex([])
        for df in context_frames.values():
            all_dates = all_dates.union(df.index)
        return all_dates.sort_values()

    def _align_to_spine(
        self,
        df: pd.DataFrame,
        spine: pd.DatetimeIndex,
        name: str,
    ) -> Optional[pd.DataFrame]:
        """
        Reindex ``df`` onto ``spine``, forward-filling gaps up to ffill_limit.
        """
        if df is None or df.empty:
            self._logger.warning("'%s' is empty — skipping in merge", name)
            return None

        try:
            aligned = df.reindex(spine)
            aligned = aligned.ffill(limit=self._cfg.ffill_limit)
            return aligned
        except Exception as exc:
            self._logger.error(
                "Failed to align '%s' to date spine: %s", name, exc
            )
            return None

    def _drop_non_trading_rows(
        self,
        unified: pd.DataFrame,
        equity_frames: Dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Remove rows where all NSE equity close columns are NaN.
        These correspond to public holidays / weekends that leaked in.
        """
        # Identify NSE close columns
        close_cols = [
            col for col in unified.columns
            if col.endswith("_close")
            and any(col.startswith(name) for name in equity_frames)
        ]

        if not close_cols:
            return unified

        # Keep rows where at least one equity close is non-NaN
        mask = unified[close_cols].notna().any(axis=1)
        dropped = (~mask).sum()
        if dropped:
            self._logger.debug(
                "Dropped %d non-trading rows from unified frame", dropped
            )
        return unified[mask]

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def summarise(df: pd.DataFrame) -> Dict:
        """Return a quick quality summary of the unified DataFrame."""
        missing = df.isna().mean().sort_values(ascending=False)
        return {
            "shape": df.shape,
            "date_range": (
                str(df.index.min().date()) if not df.empty else None,
                str(df.index.max().date()) if not df.empty else None,
            ),
            "columns": list(df.columns),
            "missing_pct_top10": missing.head(10).to_dict(),
        }
