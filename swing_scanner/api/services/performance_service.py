"""
api/services/performance_service.py
=====================================
PerformanceService — loads pre-computed backtested performance
metrics and serves them via the /performance endpoint.

The backtesting layer (Layer 5) writes a JSON file at a known path.
This service reads that file, caches it, and maps it to the
PerformanceResponse schema. No computation happens here.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, Optional

from swing_scanner.api.config import APISettings
from swing_scanner.api.models.schemas import PerformanceResponse, SymbolPerformance

logger = logging.getLogger(__name__)


class PerformanceService:
    """
    Serves pre-computed performance metrics from disk.

    Parameters
    ----------
    settings : APISettings
    """

    def __init__(self, settings: APISettings) -> None:
        self._settings   = settings
        self._cache:      Optional[PerformanceResponse] = None
        self._cache_time: float = 0.0

    # ── Public API ────────────────────────────────────────────────────────

    def get_performance(self) -> PerformanceResponse:
        """Load and return performance metrics, using TTL cache."""
        if self._is_cache_valid():
            return self._cache  # type: ignore[return-value]

        self._cache      = self._load()
        self._cache_time = time.monotonic()
        return self._cache

    # ── Private ───────────────────────────────────────────────────────────

    def _is_cache_valid(self) -> bool:
        if self._cache is None:
            return False
        age = time.monotonic() - self._cache_time
        return age < self._settings.performance_cache_ttl_secs

    def _load(self) -> PerformanceResponse:
        path = Path(self._settings.performance_cache_path)

        if not path.exists():
            logger.warning(
                "Performance cache not found at %s — returning empty metrics", path
            )
            return _empty_performance()

        try:
            with open(path, encoding="utf-8") as f:
                raw: Dict[str, Any] = json.load(f)
            logger.info("PerformanceService: loaded metrics from %s", path)
            return _map_to_response(raw)

        except Exception as exc:
            logger.error("PerformanceService: failed to load %s: %s", path, exc)
            return _empty_performance()


# ---------------------------------------------------------------------------
# Mapping helpers
# ---------------------------------------------------------------------------

def _map_to_response(raw: Dict[str, Any]) -> PerformanceResponse:
    """Map the JSON produced by the backtesting layer to PerformanceResponse."""

    per_symbol_raw = raw.get("per_symbol", {})
    per_symbol = []
    for sym, v in per_symbol_raw.items():
        per_symbol.append(SymbolPerformance(
            symbol      = v.get("symbol", sym),
            trades      = v.get("trades", 0),
            wins        = v.get("wins", 0),
            win_rate    = v.get("win_rate", 0.0),
            total_pnl   = v.get("total_pnl", 0.0),
            avg_return  = v.get("avg_return", 0.0),
            best_trade  = v.get("best_trade", 0.0),
            worst_trade = v.get("worst_trade", 0.0),
        ))

    return PerformanceResponse(
        start_date             = _parse_date(raw.get("start_date")),
        end_date               = _parse_date(raw.get("end_date")),
        calendar_days          = raw.get("calendar_days", 0),
        trading_days           = raw.get("trading_days", 0),
        initial_capital        = raw.get("initial_capital", 0.0),
        final_equity           = raw.get("final_equity", 0.0),
        total_return_pct       = raw.get("total_return_pct", 0.0),
        annualised_return_pct  = raw.get("annualised_return_pct", 0.0),
        total_trades           = raw.get("total_trades", 0),
        winning_trades         = raw.get("winning_trades", 0),
        losing_trades          = raw.get("losing_trades", 0),
        win_rate               = raw.get("win_rate", 0.0),
        avg_win_pct            = raw.get("avg_win_pct", 0.0),
        avg_loss_pct           = raw.get("avg_loss_pct", 0.0),
        profit_factor          = raw.get("profit_factor", 0.0),
        expectancy_pct         = raw.get("expectancy_pct", 0.0),
        avg_hold_days          = raw.get("avg_hold_days", 0.0),
        max_drawdown_pct       = raw.get("max_drawdown_pct", 0.0),
        sharpe_ratio           = raw.get("sharpe_ratio", 0.0),
        sortino_ratio          = raw.get("sortino_ratio", 0.0),
        calmar_ratio           = raw.get("calmar_ratio", 0.0),
        volatility_annual_pct  = raw.get("volatility_annual_pct", 0.0),
        total_costs            = raw.get("total_costs", 0.0),
        cost_drag_pct          = raw.get("cost_drag_pct", 0.0),
        per_symbol             = per_symbol,
    )


def _empty_performance() -> PerformanceResponse:
    return PerformanceResponse(
        start_date            = date.today(),
        end_date              = date.today(),
        calendar_days         = 0,
        trading_days          = 0,
        initial_capital       = 0.0,
        final_equity          = 0.0,
        total_return_pct      = 0.0,
        annualised_return_pct = 0.0,
        total_trades          = 0,
        winning_trades        = 0,
        losing_trades         = 0,
        win_rate              = 0.0,
        avg_win_pct           = 0.0,
        avg_loss_pct          = 0.0,
        profit_factor         = 0.0,
        expectancy_pct        = 0.0,
        avg_hold_days         = 0.0,
        max_drawdown_pct      = 0.0,
        sharpe_ratio          = 0.0,
        sortino_ratio         = 0.0,
        calmar_ratio          = 0.0,
        volatility_annual_pct = 0.0,
        total_costs           = 0.0,
        cost_drag_pct         = 0.0,
        per_symbol            = [],
    )


def _parse_date(val) -> date:
    if val is None:
        return date.today()
    if isinstance(val, date):
        return val
    try:
        from datetime import datetime
        return datetime.fromisoformat(str(val)).date()
    except Exception:
        return date.today()
