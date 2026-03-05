"""
api/services/data_pipeline.py
==============================
DataPipeline - wrapper around Layer 2+3.

PERFORMANCE FIX - avoids the 15s timeout:
  1. In-memory cache (30 min TTL) - fastest
  2. Saved parquet snapshot (24 h TTL) - fast (~1-3s)
  3. Live yfinance download - slow but saves parquet for next time

Run  python run_ingestion.py  once to pre-populate the parquet.
The API will then start instantly and never time out on scan.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from swing_scanner.config.settings import AppConfig

logger = logging.getLogger(__name__)

_CACHE_TTL_MINUTES = 30
_PARQUET_TTL_HOURS = 24
_PARQUET_FILENAME  = "unified_ohlcv.parquet"


class DataPipeline:

    def __init__(self, config: AppConfig) -> None:
        self._cfg         = config
        self._cache_df:   Optional[pd.DataFrame] = None
        self._cache_time: Optional[datetime]     = None
        self._parquet_path = Path(config.data_dir) / _PARQUET_FILENAME

    def get_feature_df(self, force_refresh: bool = False) -> pd.DataFrame:
        if not force_refresh and self._is_memory_cache_valid():
            logger.debug("DataPipeline: memory cache hit")
            return self._cache_df

        unified_df = self._load_unified(force_refresh)
        feature_df = self._build_features(unified_df)
        self._cache_df   = feature_df
        self._cache_time = datetime.utcnow()
        return feature_df

    def get_available_symbols(self):
        return list(self._cfg.symbols.NSE_EQUITIES)

    def invalidate_cache(self) -> None:
        self._cache_df   = None
        self._cache_time = None
        logger.info("DataPipeline: cache cleared")

    # kept for backward compat
    def _run_pipeline(self) -> pd.DataFrame:
        return self.get_feature_df()

    def _is_memory_cache_valid(self) -> bool:
        if self._cache_df is None or self._cache_time is None:
            return False
        return datetime.utcnow() - self._cache_time < timedelta(minutes=_CACHE_TTL_MINUTES)

    def _is_parquet_fresh(self) -> bool:
        if not self._parquet_path.exists():
            return False
        mtime = datetime.utcfromtimestamp(self._parquet_path.stat().st_mtime)
        age   = datetime.utcnow() - mtime
        fresh = age < timedelta(hours=_PARQUET_TTL_HOURS)
        logger.info("DataPipeline: parquet age=%.1fh fresh=%s", age.total_seconds()/3600, fresh)
        return fresh

    def _load_unified(self, force_refresh: bool) -> pd.DataFrame:
        if not force_refresh and self._is_parquet_fresh():
            try:
                df = pd.read_parquet(self._parquet_path)
                logger.info("DataPipeline: loaded parquet shape=%s", df.shape)
                return df
            except Exception as exc:
                logger.warning("DataPipeline: parquet read failed: %s", exc)

        return self._live_download()

    def _live_download(self) -> pd.DataFrame:
        logger.info("DataPipeline: starting live download (this will take ~30-60s)...")
        from swing_scanner.services.ingestion import IngestionPipeline
        result     = IngestionPipeline(self._cfg).run()
        unified_df = result.unified_df
        if not unified_df.empty:
            try:
                self._parquet_path.parent.mkdir(parents=True, exist_ok=True)
                unified_df.to_parquet(self._parquet_path)
                logger.info("DataPipeline: parquet saved -> %s", self._parquet_path)
            except Exception as exc:
                logger.warning("DataPipeline: could not save parquet: %s", exc)
        return unified_df

    def _build_features(self, unified_df: pd.DataFrame) -> pd.DataFrame:
        from swing_scanner.services.features import FeatureBuilder
        result = FeatureBuilder(self._cfg).build(unified_df)
        logger.info("DataPipeline: features ready — %s", result.summary())
        return result.feature_df