"""
api/services/data_pipeline.py
==============================
DataPipeline — thin wrapper around Layer 2 (ingestion) + Layer 3
(feature engineering) that the API services call to get fresh
feature DataFrames for prediction.

Caches the last result in memory so repeated requests within the
same trading session don't re-download data.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from swing_scanner.config.settings import AppConfig

logger = logging.getLogger(__name__)

_CACHE_TTL_MINUTES = 30


class DataPipeline:
    """
    Orchestrates ingestion → feature engineering on demand.

    Parameters
    ----------
    config : AppConfig
        Application configuration injected at startup.
    """

    def __init__(self, config: AppConfig) -> None:
        self._cfg        = config
        self._cache_df:  Optional[pd.DataFrame] = None
        self._cache_time: Optional[datetime]    = None

    # ── Public API ────────────────────────────────────────────────────────

    def get_feature_df(self, force_refresh: bool = False) -> pd.DataFrame:
        """
        Return a feature DataFrame ready for prediction.

        Uses an in-memory cache (30-minute TTL) to avoid redundant
        network calls during normal operation.

        Parameters
        ----------
        force_refresh : bool
            Bypass the cache and re-fetch + re-engineer.
        """
        if not force_refresh and self._is_cache_valid():
            logger.debug("DataPipeline: returning cached feature_df")
            return self._cache_df  # type: ignore[return-value]

        logger.info("DataPipeline: fetching fresh data...")
        feature_df = self._run_pipeline()
        self._cache_df   = feature_df
        self._cache_time = datetime.utcnow()
        return feature_df

    def get_available_symbols(self) -> list[str]:
        """Return list of NSE equity symbols configured for scanning."""
        return list(self._cfg.symbols.NSE_EQUITIES)

    def invalidate_cache(self) -> None:
        """Force the next call to get_feature_df() to re-fetch."""
        self._cache_df   = None
        self._cache_time = None
        logger.info("DataPipeline: cache invalidated")

    # ── Private ───────────────────────────────────────────────────────────

    def _is_cache_valid(self) -> bool:
        if self._cache_df is None or self._cache_time is None:
            return False
        age = datetime.utcnow() - self._cache_time
        return age < timedelta(minutes=_CACHE_TTL_MINUTES)

    def _run_pipeline(self) -> pd.DataFrame:
        """Run ingestion then feature engineering and return feature_df."""
        try:
            from swing_scanner.services.ingestion import IngestionPipeline
            from swing_scanner.services.features  import FeatureBuilder

            unified_df  = IngestionPipeline(self._cfg).get_unified_dataframe()
            feat_result = FeatureBuilder(self._cfg).build(unified_df)

            logger.info(
                "DataPipeline: pipeline complete — %s",
                feat_result.summary(),
            )
            return feat_result.feature_df

        except Exception as exc:
            logger.error("DataPipeline: pipeline failed: %s", exc)
            raise RuntimeError(f"Data pipeline failed: {exc}") from exc