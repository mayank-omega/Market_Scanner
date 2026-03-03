"""
services/backtesting/metrics_calculator.py
===========================================
MetricsCalculator — stateless computation of all performance metrics.

Accepts completed trades + equity curve, returns BacktestMetrics.
No side effects. Easy to unit-test in isolation.
"""
from __future__ import annotations

import math
import logging
from datetime import date
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from swing_scanner.config.backtest_config import BacktestConfig
from swing_scanner.core.backtest_models import (
    BacktestMetrics, SymbolMetrics, Trade, TradeStatus,
)

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Computes comprehensive performance metrics.

    Parameters
    ----------
    config : BacktestConfig
        For risk-free rate and annualisation constants.
    """

    def __init__(self, config: BacktestConfig) -> None:
        self._cfg = config

    def compute(
        self,
        trades:        List[Trade],
        equity_curve:  pd.DataFrame,
        daily_returns: pd.Series,
    ) -> BacktestMetrics:
        """Compute all metrics.

        Parameters
        ----------
        trades:
            All trades (open + closed).
        equity_curve:
            DataFrame with columns ``date`` and ``equity`` at minimum.
        daily_returns:
            Series of fractional daily portfolio returns.

        Returns
        -------
        BacktestMetrics
        """
        closed = [t for t in trades if t.status != TradeStatus.OPEN]

        # ── Dates ──────────────────────────────────────────────────────────
        start_date = _to_date(equity_curve["date"].iloc[0])
        end_date   = _to_date(equity_curve["date"].iloc[-1])
        cal_days   = max((end_date - start_date).days, 1)
        t_days     = len(equity_curve)

        # ── Capital ────────────────────────────────────────────────────────
        init    = self._cfg.initial_capital
        final   = float(equity_curve["equity"].iloc[-1])
        tot_ret = (final / init - 1) * 100
        ann_ret = (((final / init) ** (self._cfg.trading_days_per_year / max(t_days, 1))) - 1) * 100

        # ── Trade stats ────────────────────────────────────────────────────
        n = len(closed)
        winners = [t for t in closed if t.net_pnl > 0]
        losers  = [t for t in closed if t.net_pnl <= 0]
        wr      = len(winners) / n if n else 0.0

        all_rets  = [t.return_pct * 100 for t in closed]
        win_rets  = [t.return_pct * 100 for t in winners]
        loss_rets = [t.return_pct * 100 for t in losers]

        avg_win  = float(np.mean(win_rets))  if win_rets  else 0.0
        avg_loss = float(np.mean(loss_rets)) if loss_rets else 0.0
        avg_ret  = float(np.mean(all_rets))  if all_rets  else 0.0
        best     = float(max(win_rets))      if win_rets  else 0.0
        worst    = float(min(loss_rets))     if loss_rets else 0.0
        avg_hold = float(np.mean([t.hold_duration_days for t in closed
                                   if t.hold_duration_days]))

        gross_profit = sum(t.net_pnl for t in winners)
        gross_loss   = abs(sum(t.net_pnl for t in losers))
        pf           = gross_profit / gross_loss if gross_loss > 0 else float("inf")
        expectancy   = avg_win * wr + avg_loss * (1 - wr)

        # ── Drawdown ───────────────────────────────────────────────────────
        max_dd, max_dd_dur = self._drawdown(equity_curve)

        # ── Risk-adjusted ──────────────────────────────────────────────────
        sharpe  = self._sharpe(daily_returns)
        sortino = self._sortino(daily_returns)
        dd_dev  = self._downside_dev(daily_returns)
        vol_ann = float(daily_returns.std() * math.sqrt(self._cfg.trading_days_per_year) * 100) \
                  if len(daily_returns) > 1 else 0.0
        calmar  = ann_ret / abs(max_dd) if max_dd != 0 else float("inf")

        # ── Confidence tier stats ──────────────────────────────────────────
        hc_n, hc_w = _tier(closed, "High")
        mc_n, mc_w = _tier(closed, "Medium")
        lc_n, lc_w = _tier(closed, "Low")

        # ── Cost analysis ──────────────────────────────────────────────────
        total_comm = sum(t.capital_allocated * self._cfg.commission_pct * 2 for t in closed)
        total_slip = sum(t.capital_allocated * self._cfg.slippage_pct    * 2 for t in closed)
        total_stt  = sum(t.capital_allocated * self._cfg.stt_pct             for t in closed)
        total_cost = sum(t.total_cost for t in closed)
        cost_drag  = total_cost / init * 100

        return BacktestMetrics(
            start_date            = start_date,
            end_date              = end_date,
            calendar_days         = cal_days,
            trading_days          = t_days,
            initial_capital       = init,
            final_equity          = round(final,   2),
            total_return_pct      = round(tot_ret, 4),
            annualised_return_pct = round(ann_ret, 4),
            total_trades          = n,
            winning_trades        = len(winners),
            losing_trades         = len(losers),
            win_rate              = round(wr,       4),
            avg_win_pct           = round(avg_win,  4),
            avg_loss_pct          = round(avg_loss, 4),
            avg_return_pct        = round(avg_ret,  4),
            largest_win_pct       = round(best,     4),
            largest_loss_pct      = round(worst,    4),
            profit_factor         = round(pf,       4),
            expectancy_pct        = round(expectancy, 4),
            avg_hold_days         = round(avg_hold, 2),
            max_drawdown_pct      = round(max_dd,   4),
            max_drawdown_duration = max_dd_dur,
            sharpe_ratio          = round(sharpe,   4),
            sortino_ratio         = round(sortino,  4),
            calmar_ratio          = round(calmar,   4),
            volatility_annual_pct = round(vol_ann,  4),
            downside_deviation_pct= round(dd_dev * 100, 4),
            high_conf_trades      = hc_n,
            high_conf_win_rate    = round(hc_w / hc_n if hc_n else 0.0, 4),
            medium_conf_trades    = mc_n,
            medium_conf_win_rate  = round(mc_w / mc_n if mc_n else 0.0, 4),
            low_conf_trades       = lc_n,
            low_conf_win_rate     = round(lc_w / lc_n if lc_n else 0.0, 4),
            total_commission      = round(total_comm, 2),
            total_slippage_cost   = round(total_slip, 2),
            total_stt             = round(total_stt,  2),
            total_costs           = round(total_cost, 2),
            cost_drag_pct         = round(cost_drag,  4),
            per_symbol            = _per_symbol(closed),
        )

    # ── Statistical helpers ────────────────────────────────────────────────

    def _drawdown(
        self, equity_curve: pd.DataFrame
    ) -> Tuple[float, int]:
        """Return (max_drawdown_pct ≤ 0, max_drawdown_duration_days)."""
        eq    = equity_curve["equity"].values.astype(float)
        dates = equity_curve["date"].values
        peak     = eq[0]
        max_dd   = 0.0
        max_dur  = 0
        dd_start = 0

        for i, val in enumerate(eq):
            if val > peak:
                peak     = val
                dd_start = i
            dd = (val - peak) / peak * 100
            if dd < max_dd:
                max_dd = dd
            dur = int(
                (dates[i] - dates[dd_start]) / np.timedelta64(1, "D")
            ) if i > dd_start else 0
            if dur > max_dur:
                max_dur = dur

        return max_dd, max_dur

    # AFTER
    def _sharpe(self, rets: pd.Series) -> float:
        if len(rets) < 2:
            return 0.0
        excess = rets - self._cfg.risk_free_rate_daily
        std = excess.std()
        if std == 0:
            return float("inf") if excess.mean() > 0 else 0.0
        return float(excess.mean() / std * math.sqrt(self._cfg.trading_days_per_year))

    def _sortino(self, rets: pd.Series) -> float:
        if rets.empty:
            return 0.0
        dd = self._downside_dev(rets)
        if dd == 0:
            return 0.0
        excess_mean = rets.mean() - self._cfg.risk_free_rate_daily
        return float(excess_mean / dd * math.sqrt(self._cfg.trading_days_per_year))

    def _downside_dev(self, rets: pd.Series) -> float:
        if rets.empty:
            return 0.0
        neg = rets[rets < self._cfg.risk_free_rate_daily]
        if neg.empty:
            return 0.0
        return float(np.sqrt(np.mean((neg - self._cfg.risk_free_rate_daily) ** 2)))


# ── Module-level helpers ──────────────────────────────────────────────────────

def _tier(trades: List[Trade], level: str) -> Tuple[int, int]:
    t = [x for x in trades if x.confidence_level == level]
    return len(t), sum(1 for x in t if x.net_pnl > 0)


def _per_symbol(trades: List[Trade]) -> Dict[str, SymbolMetrics]:
    from collections import defaultdict
    groups: Dict[str, List[Trade]] = defaultdict(list)
    for t in trades:
        groups[t.symbol].append(t)
    result = {}
    for sym, lst in groups.items():
        wins = [x for x in lst if x.net_pnl > 0]
        rets = [x.return_pct * 100 for x in lst]
        result[sym] = SymbolMetrics(
            symbol      = sym,
            trades      = len(lst),
            wins        = len(wins),
            win_rate    = len(wins) / len(lst) if lst else 0.0,
            total_pnl   = sum(x.net_pnl for x in lst),
            avg_return  = float(np.mean(rets)) if rets else 0.0,
            best_trade  = max(rets) if rets else 0.0,
            worst_trade = min(rets) if rets else 0.0,
        )
    return result


def _to_date(val) -> date:
    if isinstance(val, date):
        return val
    return pd.Timestamp(val).date()
