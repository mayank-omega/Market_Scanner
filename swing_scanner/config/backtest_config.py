"""
config/backtest_config.py
==========================
All tunable parameters for the Backtesting Engine.
Zero magic numbers in business logic — every threshold lives here.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class BacktestConfig:
    """Complete configuration for the Backtesting Engine.

    Capital & Sizing
    ----------------
    initial_capital:
        Starting portfolio value in INR.
    capital_per_trade:
        Fixed INR per trade. If None, ``position_size_pct`` is used instead.
    position_size_pct:
        Fraction of *available* cash per trade (fallback).
    max_open_positions:
        Hard cap on simultaneous open positions. None = unlimited.

    Entry / Exit
    ------------
    entry_bullish_threshold:
        Minimum bullish probability to open a long trade.
    hold_days:
        Number of *trading* bars to hold before exit.
    allow_partial_exit:
        Exit on nearest available bar when exact exit bar is missing.

    Transaction Costs  (realistic NSE equity delivery)
    ------------------
    commission_pct:  One-way brokerage as fraction of trade value.
    slippage_pct:    One-way market impact / slippage fraction.
    stt_pct:         Securities Transaction Tax (sell-side only).
    stamp_duty_pct:  Stamp duty (buy-side only).

    Risk Metrics
    ------------
    risk_free_rate_annual:
        Annual risk-free rate for Sharpe/Sortino. ≈ India 10Y G-Sec.
    trading_days_per_year:
        Used to annualise all metrics.
    """

    # Capital
    initial_capital:        float          = 1_000_000.0
    capital_per_trade:      Optional[float] = 50_000.0
    position_size_pct:      float          = 0.05
    max_open_positions:     Optional[int]  = 10

    # Entry / Exit
    entry_bullish_threshold: float = 0.65
    hold_days:               int   = 3
    allow_partial_exit:      bool  = True

    # Transaction costs (NSE equity delivery)
    commission_pct:  float = 0.0005
    slippage_pct:    float = 0.0005
    stt_pct:         float = 0.001
    stamp_duty_pct:  float = 0.00015

    # Risk metrics
    risk_free_rate_annual:  float = 0.065
    trading_days_per_year:  int   = 252

    # Output
    results_dir: Path = Path("backtest_results")

    @property
    def risk_free_rate_daily(self) -> float:
        return (1 + self.risk_free_rate_annual) ** (1 / self.trading_days_per_year) - 1

    @property
    def total_entry_cost_pct(self) -> float:
        return self.commission_pct + self.slippage_pct + self.stamp_duty_pct

    @property
    def total_exit_cost_pct(self) -> float:
        return self.commission_pct + self.slippage_pct + self.stt_pct
