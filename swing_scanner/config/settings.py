"""
config/settings.py
==================
Central configuration module for the Swing Market Scanner.
All environment-dependent values, ticker symbols, and ingestion
parameters are declared here — never hardcoded in business logic.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
LOG_DIR: Path = BASE_DIR / "logs"
DB_PATH: Path = DATA_DIR / "swing_scanner.db"

# Ensure directories exist at import time (idempotent)
DATA_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Symbol catalogue
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SymbolConfig:
    """
    Canonical ticker definitions used by the ingestion layer.

    Yahoo Finance tickers are used throughout; NSE equities require
    the '.NS' suffix while index instruments use their native symbols.
    """

    # ── Contextual / macro instruments ──────────────────────────────────────
    SP500: str = "^GSPC"          # S&P 500 Index
    CRUDE_OIL: str = "CL=F"       # WTI Crude Futures (front month)
    USDINR: str = "USDINR=X"      # USD/INR spot rate
    INDIA_VIX: str = "^INDIAVIX"  # NSE India VIX

    # ── NSE benchmark ────────────────────────────────────────────────────────
    NIFTY50: str = "^NSEI"        # Nifty 50 Index

    # ── Default NSE equity universe (Nifty 50 large-caps) ───────────────────
    NSE_EQUITIES: List[str] = field(default_factory=lambda: [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
        "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "BAJFINANCE.NS",
        "KOTAKBANK.NS", "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS",
        "SUNPHARMA.NS", "TITAN.NS", "ULTRACEMCO.NS", "WIPRO.NS", "NTPC.NS",
    ])

    # ── Human-readable column name for each context ticker ──────────────────
    CONTEXT_TICKER_MAP: Dict[str, str] = field(default_factory=lambda: {
        "^GSPC":     "sp500",
        "CL=F":      "crude_oil",
        "USDINR=X":  "usdinr",
        "^INDIAVIX": "india_vix",
        "^NSEI":     "nifty50",
    })


# ---------------------------------------------------------------------------
# Ingestion parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IngestionConfig:
    """
    Controls data-fetch behaviour: look-back window, retry logic,
    timezone handling, and quality thresholds.
    """

    # How many calendar days of history to pull by default
    default_lookback_days: int = 1825

    # Maximum tolerated missing-value ratio per column before the
    # column is dropped entirely (0.30 = 30 %)
    max_missing_ratio: float = 0.30

    # yfinance download chunk size (avoids gateway timeouts on bulk pulls)
    yf_batch_size: int = 10

    # Number of retry attempts for failed network requests
    max_retries: int = 3

    # Seconds to wait between retries (exponential back-off multiplied by attempt)
    retry_backoff_base: float = 2.0

    # Reference timezone — IST is UTC+5:30; yfinance returns UTC dates for
    # daily bars so we normalise everything to tz-naive IST midnight.
    reference_tz: str = "Asia/Kolkata"

    # Minimum number of rows required for a symbol to be kept in the merged frame
    min_rows_required: int = 50

    # Forward-fill limit (trading days) for small gaps (e.g. US holidays)
    ffill_limit: int = 3


# ---------------------------------------------------------------------------
# Feature Engineering parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureConfig:
    """
    All tunable parameters for the Feature Engineering layer.
    Change values here — never hardcode them inside indicator functions.
    """

    # ── RSI ──────────────────────────────────────────────────────────────────
    rsi_period: int = 14

    # ── MACD ─────────────────────────────────────────────────────────────────
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9

    # ── ATR ──────────────────────────────────────────────────────────────────
    atr_period: int = 14

    # ── Momentum ─────────────────────────────────────────────────────────────
    momentum_short: int = 3    # 3-day momentum
    momentum_long: int = 5     # 5-day momentum

    # ── Volume spike ─────────────────────────────────────────────────────────
    volume_spike_window: int = 20   # rolling window for average volume

    # ── VIX normalisation ────────────────────────────────────────────────────
    vix_window: int = 252           # 1-year rolling window for z-score

    # ── Derived scores ───────────────────────────────────────────────────────
    trend_ema_fast: int = 10
    trend_ema_slow: int = 30

    # ── NaN handling ─────────────────────────────────────────────────────────
    # Maximum fraction of NaN in a feature column before it is dropped
    max_feature_nan_ratio: float = 0.50

    # Minimum rows required after feature NaN rows are dropped
    min_feature_rows: int = 30


# ---------------------------------------------------------------------------
# Application-level config (aggregates all sub-configs)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AppConfig:
    """
    Top-level configuration object injected across all services.
    Instantiate once at application startup and pass by reference.
    """

    symbols: SymbolConfig = field(default_factory=SymbolConfig)
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)

    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_format: str = (
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )

    # Database
    db_path: Path = DB_PATH

    # Feature engineering config
    features: FeatureConfig = field(default_factory=FeatureConfig)

    # Data cache directory (raw parquet snapshots)
    data_dir: Path = DATA_DIR
    log_dir: Path = LOG_DIR


# ---------------------------------------------------------------------------
# Module-level singleton — importable directly when needed
# ---------------------------------------------------------------------------
app_config = AppConfig()

