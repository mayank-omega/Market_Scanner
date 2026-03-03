"""
api/models/schemas.py
=====================
Pydantic v2 request/response schemas for the Swing Scanner API.

All external-facing data shapes live here — never expose internal
dataclasses (Trade, FeatureResult etc.) directly over the wire.
"""
from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class SignalDirection(str, Enum):
    BULLISH  = "BULLISH"
    BEARISH  = "BEARISH"
    NEUTRAL  = "NEUTRAL"


class ConfidenceLevel(str, Enum):
    HIGH   = "High"
    MEDIUM = "Medium"
    LOW    = "Low"


class SortBy(str, Enum):
    CONFIDENCE    = "confidence"
    EXPECTED_MOVE = "expected_move"
    RISK_SCORE    = "risk_score"
    SYMBOL        = "symbol"


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------

class MacroSnapshot(BaseModel):
    """Latest macro indicator values at prediction time."""
    sp500_daily_return:   Optional[float] = Field(None, description="S&P 500 1-day return (%)")
    crude_oil_return:     Optional[float] = Field(None, description="Crude oil 1-day return (%)")
    usdinr_return:        Optional[float] = Field(None, description="USD/INR 1-day return (%)")
    india_vix_zscore:     Optional[float] = Field(None, description="India VIX rolling z-score")
    global_market_bias:   Optional[float] = Field(None, description="Composite global bias [-1, 1]")


class TechnicalSnapshot(BaseModel):
    """Key technical indicator values for a single stock."""
    rsi_14:          Optional[float] = Field(None, ge=0,  le=100)
    macd_histogram:  Optional[float] = None
    atr_14:          Optional[float] = Field(None, ge=0)
    momentum_3d:     Optional[float] = None
    momentum_5d:     Optional[float] = None
    volume_spike:    Optional[float] = Field(None, ge=0)
    trend_strength:  Optional[float] = Field(None, ge=-1, le=1)
    volatility_score:Optional[float] = Field(None, ge=0,  le=1)


# ---------------------------------------------------------------------------
# /predict/{stock}
# ---------------------------------------------------------------------------

class PredictionResponse(BaseModel):
    """Full prediction for a single NSE stock."""
    symbol:             str
    as_of_date:         date
    direction:          SignalDirection
    bullish_probability:float  = Field(..., ge=0.0, le=1.0)
    confidence_level:   ConfidenceLevel
    confidence_score:   float  = Field(..., ge=0.0, le=1.0)
    risk_score:         int    = Field(..., ge=1, le=5)
    expected_move_pct:  float  = Field(..., description="Expected price move over hold period (%)")
    hold_days:          int    = Field(..., description="Recommended hold period (trading days)")
    current_price:      Optional[float] = None
    target_price:       Optional[float] = None
    stop_loss_price:    Optional[float] = None
    technicals:         TechnicalSnapshot
    macro:              MacroSnapshot
    model_version:      str
    generated_at:       datetime = Field(default_factory=datetime.utcnow)

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


# ---------------------------------------------------------------------------
# /scan
# ---------------------------------------------------------------------------

class ScanEntry(BaseModel):
    """Single stock entry in the scan results list."""
    rank:               int
    symbol:             str
    direction:          SignalDirection
    bullish_probability:float  = Field(..., ge=0.0, le=1.0)
    confidence_level:   ConfidenceLevel
    confidence_score:   float  = Field(..., ge=0.0, le=1.0)
    risk_score:         int    = Field(..., ge=1, le=5)
    expected_move_pct:  float
    current_price:      Optional[float] = None
    trend_strength:     Optional[float] = None
    volume_spike:       Optional[float] = None
    rsi_14:             Optional[float] = None


class ScanResponse(BaseModel):
    """Response envelope for the market scan endpoint."""
    as_of_date:         date
    total_scanned:      int
    total_signals:      int
    results:            List[ScanEntry]
    sort_by:            SortBy
    min_confidence:     float
    generated_at:       datetime = Field(default_factory=datetime.utcnow)

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


# ---------------------------------------------------------------------------
# /performance
# ---------------------------------------------------------------------------

class SymbolPerformance(BaseModel):
    symbol:      str
    trades:      int
    wins:        int
    win_rate:    float
    total_pnl:   float
    avg_return:  float
    best_trade:  float
    worst_trade: float


class PerformanceResponse(BaseModel):
    """Backtested or live performance metrics."""
    # Period
    start_date:             date
    end_date:               date
    calendar_days:          int
    trading_days:           int

    # Capital
    initial_capital:        float
    final_equity:           float
    total_return_pct:       float
    annualised_return_pct:  float

    # Trade stats
    total_trades:           int
    winning_trades:         int
    losing_trades:          int
    win_rate:               float
    avg_win_pct:            float
    avg_loss_pct:           float
    profit_factor:          float
    expectancy_pct:         float
    avg_hold_days:          float

    # Risk metrics
    max_drawdown_pct:       float
    sharpe_ratio:           float
    sortino_ratio:          float
    calmar_ratio:           float
    volatility_annual_pct:  float

    # Costs
    total_costs:            float
    cost_drag_pct:          float

    # Per symbol breakdown
    per_symbol:             List[SymbolPerformance]

    generated_at:           datetime = Field(default_factory=datetime.utcnow)

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


# ---------------------------------------------------------------------------
# Health / Error
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status:      str = "ok"
    version:     str
    model_loaded:bool
    uptime_secs: float


class ErrorDetail(BaseModel):
    code:    str
    message: str
    detail:  Optional[Any] = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
