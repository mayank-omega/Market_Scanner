"""
api/config.py
=============
API-layer configuration — environment-driven, never hardcoded.
Loaded once at startup via get_api_settings() dependency.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class APISettings(BaseSettings):
    """
    All API configuration values.
    Reads from environment variables or a .env file at project root.
    Override any value by setting the corresponding env var.

    Example .env:
        API_TITLE=Swing Scanner
        MODEL_DIR=D:/Ai_SMS/models
        MIN_CONFIDENCE_DEFAULT=0.60
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="API_",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Server ────────────────────────────────────────────────────────────
    title:       str = "Swing Scanner API"
    description: str = "AI-powered NSE swing trading signal service"
    version:     str = "1.0.0"
    host:        str = "0.0.0.0"
    port:        int = 8000
    debug:       bool = False

    # ── CORS ─────────────────────────────────────────────────────────────
    cors_origins: List[str] = ["*"]

    # ── ML Model ──────────────────────────────────────────────────────────
    model_dir: Path = Path("models")

    # ── Scan defaults ─────────────────────────────────────────────────────
    min_confidence_default: float = 0.55
    top_n_default:          int   = 10
    max_top_n:              int   = 50

    # ── Performance data ──────────────────────────────────────────────────
    # Path to a pre-computed BacktestResult JSON (produced by backtesting layer)
    performance_cache_path: Path = Path("data/performance_cache.json")

    # How many seconds before performance cache is considered stale
    performance_cache_ttl_secs: int = 3600


@lru_cache(maxsize=1)
def get_api_settings() -> APISettings:
    """Return a cached singleton of APISettings."""
    return APISettings()
