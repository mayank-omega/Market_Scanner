"""
core/models.py
==============
Typed data-transfer objects (DTOs) shared between ingestion sub-services.
Using dataclasses keeps them lightweight — no ORM dependency at this layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import List, Optional

import pandas as pd


class AssetClass(Enum):
    NSE_EQUITY = auto()
    NSE_INDEX = auto()
    US_INDEX = auto()
    COMMODITY = auto()
    FOREX = auto()
    VOLATILITY = auto()


@dataclass
class RawTickerData:
    """
    Holds raw OHLCV data for a single ticker before any cleaning.
    Produced by fetcher services; consumed by the cleaner/merger.
    """

    ticker: str                      # Yahoo Finance symbol
    canonical_name: str              # Human-readable column prefix (e.g. 'sp500')
    asset_class: AssetClass
    df: pd.DataFrame                 # Raw DataFrame from yfinance
    fetch_timestamp: datetime = field(default_factory=datetime.utcnow)
    errors: List[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return self.df is None or self.df.empty

    @property
    def row_count(self) -> int:
        return 0 if self.is_empty else len(self.df)


@dataclass
class IngestionResult:
    """
    Final output of the ingestion pipeline — a clean, unified DataFrame
    alongside metadata about what was fetched and any warnings raised.
    """

    unified_df: pd.DataFrame
    symbols_fetched: List[str]
    symbols_failed: List[str]
    warnings: List[str]
    ingestion_timestamp: datetime = field(default_factory=datetime.utcnow)
    date_range_start: Optional[datetime] = None
    date_range_end: Optional[datetime] = None

    @property
    def success_rate(self) -> float:
        total = len(self.symbols_fetched) + len(self.symbols_failed)
        if total == 0:
            return 0.0
        return len(self.symbols_fetched) / total

    def summary(self) -> str:
        return (
            f"IngestionResult | "
            f"rows={len(self.unified_df)} | "
            f"cols={len(self.unified_df.columns)} | "
            f"fetched={len(self.symbols_fetched)} | "
            f"failed={len(self.symbols_failed)} | "
            f"warnings={len(self.warnings)} | "
            f"success_rate={self.success_rate:.1%}"
        )


@dataclass
class FeatureResult:
    """
    Output of the Feature Engineering pipeline.

    Wraps the enriched DataFrame alongside metadata about what was
    computed, which symbols were processed, and any warnings raised.
    """

    feature_df: pd.DataFrame          # Unified df + all engineered features
    symbols_processed: List[str]       # Symbols features were built for
    features_added: List[str]          # Column names of every new feature
    warnings: List[str]
    engineering_timestamp: datetime = field(default_factory=datetime.utcnow)

    @property
    def shape(self) -> tuple:
        return self.feature_df.shape

    def summary(self) -> str:
        return (
            f"FeatureResult | "
            f"rows={self.shape[0]} | "
            f"cols={self.shape[1]} | "
            f"symbols={len(self.symbols_processed)} | "
            f"features_added={len(self.features_added)} | "
            f"warnings={len(self.warnings)}"
        )
