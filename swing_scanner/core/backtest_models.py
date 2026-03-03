"""
core/backtest_models.py
========================
All dataclasses for the Backtesting Engine.
Immutable where meaningful; mutable only where the simulation mutates state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


# ── Enumerations ──────────────────────────────────────────────────────────────

class TradeStatus(str, Enum):
    OPEN    = "OPEN"
    CLOSED  = "CLOSED"
    FORCED  = "FORCED"   # closed at end-of-data


class ExitReason(str, Enum):
    HOLD_EXPIRED = "HOLD_EXPIRED"   # normal 3-day hold expired
    END_OF_DATA  = "END_OF_DATA"    # backtest ended before hold expired
    STOP_LOSS    = "STOP_LOSS"      # future extension hook


# ── Single trade record ───────────────────────────────────────────────────────

@dataclass
class Trade:
    """Full lifecycle record of one swing trade."""

    trade_id:            int
    symbol:              str
    entry_date:          date
    entry_price_raw:     float    # close price on entry bar (before costs)
    entry_price_eff:     float    # effective price after slippage + stamp duty
    shares:              float    # quantity (fractional allowed)
    capital_allocated:   float    # INR deployed at entry

    # Signal metadata (for analysis by confidence tier)
    bullish_probability: float
    confidence_level:    str      # Low | Medium | High
    confidence_score:    float
    risk_score:          int
    model_version:       str

    planned_exit_date:   date     # entry_date + hold_days trading bars

    # Filled on close
    status:              TradeStatus     = TradeStatus.OPEN
    exit_date:           Optional[date]  = None
    exit_price_raw:      Optional[float] = None
    exit_price_eff:      Optional[float] = None
    exit_reason:         Optional[ExitReason] = None

    # P&L (populated on close)
    gross_pnl:  float = 0.0
    net_pnl:    float = 0.0
    return_pct: float = 0.0   # net_pnl / capital_allocated
    total_cost: float = 0.0   # total friction (commission + slippage + STT + stamp)

    @property
    def is_winner(self) -> bool:
        return self.net_pnl > 0

    @property
    def hold_duration_days(self) -> Optional[int]:
        if self.exit_date:
            return (self.exit_date - self.entry_date).days
        return None

    def __str__(self) -> str:
        pct = f"{self.return_pct:+.2%}" if self.status != TradeStatus.OPEN else "OPEN"
        return (
            f"Trade({self.trade_id} | {self.symbol} | "
            f"{self.entry_date}→{self.exit_date or '...'} | {pct})"
        )


# ── Daily portfolio snapshot ──────────────────────────────────────────────────

@dataclass
class PortfolioSnapshot:
    """End-of-bar portfolio state captured every trading day."""
    date:                 date
    cash:                 float
    open_positions_value: float
    total_equity:         float
    open_trades_count:    int
    daily_pnl:            float
    cumulative_pnl:       float


# ── Performance metrics ───────────────────────────────────────────────────────

@dataclass
class BacktestMetrics:
    """Comprehensive performance metrics from a completed backtest run."""

    # Period
    start_date:            date
    end_date:              date
    calendar_days:         int
    trading_days:          int

    # Capital
    initial_capital:       float
    final_equity:          float
    total_return_pct:      float
    annualised_return_pct: float

    # Trade statistics
    total_trades:          int
    winning_trades:        int
    losing_trades:         int
    win_rate:              float
    avg_win_pct:           float
    avg_loss_pct:          float
    avg_return_pct:        float
    largest_win_pct:       float
    largest_loss_pct:      float
    profit_factor:         float   # gross_wins / abs(gross_losses)
    expectancy_pct:        float   # avg_win*wr + avg_loss*(1-wr)
    avg_hold_days:         float

    # Risk-adjusted returns
    max_drawdown_pct:      float
    max_drawdown_duration: int     # calendar days in worst drawdown
    sharpe_ratio:          float
    sortino_ratio:         float
    calmar_ratio:          float   # annualised_return / abs(max_drawdown)
    volatility_annual_pct: float
    downside_deviation_pct:float

    # Confidence tier breakdown
    high_conf_trades:      int
    high_conf_win_rate:    float
    medium_conf_trades:    int
    medium_conf_win_rate:  float
    low_conf_trades:       int
    low_conf_win_rate:     float

    # Transaction cost analysis
    total_commission:      float
    total_slippage_cost:   float
    total_stt:             float
    total_costs:           float
    cost_drag_pct:         float   # total_costs / initial_capital * 100

    # Per-symbol breakdown
    per_symbol:            Dict[str, "SymbolMetrics"] = field(default_factory=dict)

    def summary_str(self) -> str:
        w = 60
        lines = [
            "═" * w,
            "  BACKTEST PERFORMANCE SUMMARY",
            "═" * w,
            f"  Period            : {self.start_date} → {self.end_date}",
            f"  Calendar Days     : {self.calendar_days}  |  Trading Days: {self.trading_days}",
            f"  Initial Capital   : ₹{self.initial_capital:>12,.0f}",
            f"  Final Equity      : ₹{self.final_equity:>12,.0f}",
            f"  Total Return      : {self.total_return_pct:>+9.2f}%",
            f"  Annualised Return : {self.annualised_return_pct:>+9.2f}%",
            "─" * w,
            f"  Total Trades      : {self.total_trades:>6}",
            f"  Win Rate          : {self.win_rate:>9.2%}",
            f"  Avg Win           : {self.avg_win_pct:>+9.2f}%",
            f"  Avg Loss          : {self.avg_loss_pct:>+9.2f}%",
            f"  Largest Win       : {self.largest_win_pct:>+9.2f}%",
            f"  Largest Loss      : {self.largest_loss_pct:>+9.2f}%",
            f"  Profit Factor     : {self.profit_factor:>9.2f}",
            f"  Expectancy        : {self.expectancy_pct:>+9.2f}%",
            f"  Avg Hold (days)   : {self.avg_hold_days:>9.1f}",
            "─" * w,
            f"  Max Drawdown      : {self.max_drawdown_pct:>+9.2f}%  ({self.max_drawdown_duration}d)",
            f"  Sharpe Ratio      : {self.sharpe_ratio:>9.3f}",
            f"  Sortino Ratio     : {self.sortino_ratio:>9.3f}",
            f"  Calmar Ratio      : {self.calmar_ratio:>9.3f}",
            f"  Annual Volatility : {self.volatility_annual_pct:>9.2f}%",
            "─" * w,
            f"  High Conf Acc     : {self.high_conf_win_rate:>9.2%}  (n={self.high_conf_trades})",
            f"  Med  Conf Acc     : {self.medium_conf_win_rate:>9.2%}  (n={self.medium_conf_trades})",
            f"  Low  Conf Acc     : {self.low_conf_win_rate:>9.2%}  (n={self.low_conf_trades})",
            "─" * w,
            f"  Total Costs       : ₹{self.total_costs:>10,.0f}",
            f"  Cost Drag         : {self.cost_drag_pct:>9.3f}%  of initial capital",
            "═" * w,
        ]
        return "\n".join(lines)


@dataclass
class SymbolMetrics:
    """Per-symbol performance breakdown."""
    symbol:      str
    trades:      int
    wins:        int
    win_rate:    float
    total_pnl:   float
    avg_return:  float
    best_trade:  float
    worst_trade: float


# ── Full backtest result ──────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    """Everything produced by a single backtest run."""
    config_summary:  str
    metrics:         BacktestMetrics
    trades:          List[Trade]
    equity_curve:    pd.DataFrame    # cols: date, equity, cash, drawdown_pct, ...
    daily_returns:   pd.Series       # index=date, values=fractional daily returns
    snapshots:       List[PortfolioSnapshot]

    def to_trades_df(self) -> pd.DataFrame:
        """Closed trades as a tidy DataFrame — ready for CSV export."""
        rows = []
        for t in self.trades:
            if t.status != TradeStatus.OPEN:
                rows.append({
                    "trade_id":         t.trade_id,
                    "symbol":           t.symbol,
                    "entry_date":       t.entry_date,
                    "exit_date":        t.exit_date,
                    "hold_days":        t.hold_duration_days,
                    "entry_price_eff":  t.entry_price_eff,
                    "exit_price_eff":   t.exit_price_eff,
                    "shares":           t.shares,
                    "capital":          t.capital_allocated,
                    "gross_pnl":        t.gross_pnl,
                    "net_pnl":          t.net_pnl,
                    "return_pct":       round(t.return_pct * 100, 4),
                    "total_cost":       t.total_cost,
                    "bullish_prob":     t.bullish_probability,
                    "confidence_level": t.confidence_level,
                    "risk_score":       t.risk_score,
                    "exit_reason":      t.exit_reason.value if t.exit_reason else None,
                    "is_winner":        t.is_winner,
                })
        return pd.DataFrame(rows)
