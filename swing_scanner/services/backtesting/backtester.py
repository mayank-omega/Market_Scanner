"""
services/backtesting/backtester.py
====================================
Backtester — event-driven, bar-by-bar swing trade simulation engine.

Anti-leakage guarantee
-----------------------
  Signal observed at close of bar T
  → Trade entered at OPEN of bar T+1
    (simulated as T+1 close ± realistic slippage — conservative proxy)
  → Trade closed at close of bar T + hold_days
  → Zero future information contaminates any entry or exit price.

Realistic cost model
---------------------
  Entry side : close_price × (1 + slippage_pct + stamp_duty_pct)
  Exit  side : close_price × (1 − slippage_pct − stt_pct)
  Commission : applied both sides = capital × commission_pct × 2
  All costs are deducted from net_pnl; gross_pnl is pre-cost.

Usage::

    from swing_scanner.services.backtesting import Backtester, SignalGenerator
    from swing_scanner.config.backtest_config import BacktestConfig

    cfg     = BacktestConfig()
    signals = SignalGenerator(cfg).from_predictions_df(pred_df, price_df)
    result  = Backtester(cfg).run(price_df, signals)

    print(result.metrics.summary_str())
    Backtester(cfg).save_results(result)
"""
from __future__ import annotations

import logging
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from swing_scanner.config.backtest_config import BacktestConfig
from swing_scanner.core.backtest_exceptions import (
    ConfigurationError, InsufficientDataError,
    PriceDataMissingError, SignalDataMissingError,
)
from swing_scanner.core.backtest_models import (
    BacktestResult, ExitReason, PortfolioSnapshot,
    Trade, TradeStatus,
)
from swing_scanner.services.backtesting.metrics_calculator import MetricsCalculator
from swing_scanner.services.backtesting.signal_generator import SignalRecord

logger = logging.getLogger(__name__)

# Type alias
PriceIndex = Dict[Tuple[str, date], float]


class Backtester:
    """Bar-by-bar swing trade simulation engine.

    Parameters
    ----------
    config : BacktestConfig
        All trading rules, costs, and capital settings.
    """

    def __init__(self, config: Optional[BacktestConfig] = None) -> None:
        self._cfg        = config or BacktestConfig()
        self._calculator = MetricsCalculator(self._cfg)

    # ── Public API ─────────────────────────────────────────────────────────

    def run(
        self,
        price_df:   pd.DataFrame,
        signal_map: Dict[date, List[SignalRecord]],
        symbols:    Optional[List[str]] = None,
        start_date: Optional[date]      = None,
        end_date:   Optional[date]      = None,
    ) -> BacktestResult:
        """Run the full backtest simulation.

        Parameters
        ----------
        price_df:
            Feature/price DataFrame from FeatureBuilder.
            Must have DatetimeIndex (ascending) and columns
            ``{symbol_lower}_close`` for each traded symbol.
        signal_map:
            ``{date: [SignalRecord, ...]}`` from SignalGenerator.
        symbols:
            Restrict to these symbols.  None = all symbols in signal_map.
        start_date / end_date:
            Clip the simulation to this date range.

        Returns
        -------
        BacktestResult
        """
        self._validate_config()
        price_df = _normalise_index(price_df)

        all_bar_dates = sorted(price_df.index.date)
        bt_start = start_date or all_bar_dates[0]
        bt_end   = end_date   or all_bar_dates[-1]
        bar_dates = [d for d in all_bar_dates if bt_start <= d <= bt_end]

        if len(bar_dates) < self._cfg.hold_days + 5:
            raise InsufficientDataError(
                f"Only {len(bar_dates)} bars in {bt_start}→{bt_end}. "
                f"Need at least {self._cfg.hold_days + 5}."
            )
        if not signal_map:
            raise SignalDataMissingError("signal_map is empty.")

        logger.info(
            "=== Backtester.run | %s → %s | %d bars | capital=₹%s ===",
            bt_start, bt_end, len(bar_dates), f"{self._cfg.initial_capital:,.0f}",
        )

        # ── State ──────────────────────────────────────────────────────────
        cash:          float       = self._cfg.initial_capital
        open_trades:   List[Trade] = []
        all_trades:    List[Trade] = []
        snapshots:     List[PortfolioSnapshot] = []
        trade_id:      int         = 0
        prev_equity:   float       = self._cfg.initial_capital
        price_index:   PriceIndex  = self._build_price_index(price_df)

        # ── Bar loop ───────────────────────────────────────────────────────
        for bar_date in bar_dates:

            # ── Step 1: Exit trades whose hold period expired ──────────────
            still_open: List[Trade] = []
            for trade in open_trades:
                if trade.planned_exit_date <= bar_date:
                    closed = self._exit_trade(
                        trade, bar_date, price_index, bar_dates,
                        ExitReason.HOLD_EXPIRED,
                    )
                    if closed is not None:
                        cash += closed.capital_allocated + closed.net_pnl
                        all_trades.append(closed)
                    else:
                        still_open.append(trade)   # price unavailable — keep open
                else:
                    still_open.append(trade)
            open_trades = still_open

            # ── Step 2: Evaluate signals → new entries ─────────────────────
            day_signals = _filter_signals(signal_map.get(bar_date, []), symbols)

            for sig in day_signals:
                # Entry threshold check
                if sig.bullish_prob <= self._cfg.entry_bullish_threshold:
                    continue

                # Position limit check
                if (self._cfg.max_open_positions is not None and
                        len(open_trades) >= self._cfg.max_open_positions):
                    break

                # Capital check
                alloc = self._compute_allocation(cash)
                if alloc <= 0 or cash < alloc:
                    break

                # Entry bar = next trading bar (no same-day execution)
                entry_bar = _next_bar(bar_date, bar_dates)
                if entry_bar is None:
                    continue

                entry_raw = price_index.get((sig.symbol.upper(), entry_bar))
                if entry_raw is None:
                    continue

                # Effective entry price (slippage + stamp duty on buy side)
                entry_eff = entry_raw * (
                    1 + self._cfg.slippage_pct + self._cfg.stamp_duty_pct
                )
                shares  = alloc / entry_eff
                capital = shares * entry_eff

                if capital > cash:
                    continue

                # Planned exit = hold_days trading bars after entry
                exit_bar = _nth_bar_after(entry_bar, self._cfg.hold_days, bar_dates)

                trade_id += 1
                new_trade = Trade(
                    trade_id            = trade_id,
                    symbol              = sig.symbol.upper(),
                    entry_date          = entry_bar,
                    entry_price_raw     = round(entry_raw, 4),
                    entry_price_eff     = round(entry_eff, 4),
                    shares              = round(shares, 6),
                    capital_allocated   = round(capital, 2),
                    bullish_probability = sig.bullish_prob,
                    confidence_level    = sig.confidence_level,
                    confidence_score    = sig.confidence_score,
                    risk_score          = sig.risk_score,
                    model_version       = sig.model_version,
                    planned_exit_date   = exit_bar or bar_dates[-1],
                )
                cash -= capital
                open_trades.append(new_trade)
                logger.debug(
                    "ENTRY  #%d %s @ ₹%.2f × %.4f  bull=%.2f%%",
                    trade_id, sig.symbol, entry_eff,
                    shares, sig.bullish_prob * 100,
                )

            # ── Step 3: Mark-to-market open positions ──────────────────────
            open_value = self._mtm(open_trades, bar_date, price_index)
            total_eq   = cash + open_value

            # ── Step 4: Snapshot ───────────────────────────────────────────
            snapshots.append(PortfolioSnapshot(
                date                 = bar_date,
                cash                 = round(cash, 2),
                open_positions_value = round(open_value, 2),
                total_equity         = round(total_eq, 2),
                open_trades_count    = len(open_trades),
                daily_pnl            = round(total_eq - prev_equity, 2),
                cumulative_pnl       = round(total_eq - self._cfg.initial_capital, 2),
            ))
            prev_equity = total_eq

        # ── Force-close any remaining open trades at end of data ───────────
        last_date = bar_dates[-1]
        for trade in open_trades:
            closed = self._exit_trade(
                trade, last_date, price_index, bar_dates, ExitReason.END_OF_DATA
            )
            if closed is not None:
                cash += closed.capital_allocated + closed.net_pnl
                all_trades.append(closed)
            else:
                trade.status = TradeStatus.FORCED
                all_trades.append(trade)

        logger.info(
            "Simulation complete: %d total trades | ₹%.0f final equity",
            len(all_trades), cash,
        )

        # ── Post-processing ────────────────────────────────────────────────
        equity_curve  = _build_equity_curve(snapshots)
        daily_returns = _compute_daily_returns(equity_curve)
        metrics       = self._calculator.compute(all_trades, equity_curve, daily_returns)

        cfg_summary = (
            f"initial=₹{self._cfg.initial_capital:,.0f} | "
            f"per_trade=₹{self._cfg.capital_per_trade:,.0f} | "
            f"threshold={self._cfg.entry_bullish_threshold:.0%} | "
            f"hold={self._cfg.hold_days}d | "
            f"commission={self._cfg.commission_pct:.4%} | "
            f"slippage={self._cfg.slippage_pct:.4%}"
        )

        return BacktestResult(
            config_summary = cfg_summary,
            metrics        = metrics,
            trades         = all_trades,
            equity_curve   = equity_curve,
            daily_returns  = daily_returns,
            snapshots      = snapshots,
        )

    def save_results(
        self, result: BacktestResult, prefix: str = "backtest"
    ) -> Path:
        """Save equity curve, trades, and summary report to ``results_dir``.

        Returns the output directory path.
        """
        from datetime import datetime
        out = self._cfg.results_dir
        out.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        result.equity_curve.to_csv(out / f"{prefix}_equity_{ts}.csv", index=False)
        result.to_trades_df().to_csv(out / f"{prefix}_trades_{ts}.csv", index=False)
        (out / f"{prefix}_summary_{ts}.txt").write_text(
            result.metrics.summary_str() + "\n\n" + result.config_summary,
            encoding="utf-8",
        )
        logger.info("Results saved → %s", out)
        return out

    # ── Internal simulation helpers ────────────────────────────────────────

    def _exit_trade(
        self,
        trade:       Trade,
        exit_date:   date,
        price_index: PriceIndex,
        bar_dates:   List[date],
        reason:      ExitReason,
    ) -> Optional[Trade]:
        """Close trade at exit_date.  Returns None if no price available."""
        exit_raw = price_index.get((trade.symbol, exit_date))

        # Try nearby bars if exact date missing (holiday / gap)
        if exit_raw is None and self._cfg.allow_partial_exit:
            exit_raw, exit_date = _nearby_price(
                trade.symbol, exit_date, price_index
            )

        if exit_raw is None:
            logger.warning(
                "No exit price %s %s — trade #%d stays open",
                trade.symbol, exit_date, trade.trade_id,
            )
            return None

        # Effective exit (slippage + STT on sell side)
        exit_eff = exit_raw * (1 - self._cfg.slippage_pct - self._cfg.stt_pct)

        gross_pnl  = (exit_eff - trade.entry_price_eff) * trade.shares
        entry_cost = trade.capital_allocated * (
            self._cfg.commission_pct + self._cfg.stamp_duty_pct
        )
        exit_value = exit_eff * trade.shares
        exit_cost  = exit_value * (self._cfg.commission_pct + self._cfg.stt_pct)
        total_cost = entry_cost + exit_cost
        net_pnl    = gross_pnl - total_cost
        ret_pct    = net_pnl / trade.capital_allocated

        trade.status         = TradeStatus.CLOSED
        trade.exit_date      = exit_date
        trade.exit_price_raw = round(exit_raw, 4)
        trade.exit_price_eff = round(exit_eff, 4)
        trade.exit_reason    = reason
        trade.gross_pnl      = round(gross_pnl,  2)
        trade.net_pnl        = round(net_pnl,    2)
        trade.return_pct     = round(ret_pct,    6)
        trade.total_cost     = round(total_cost, 2)

        logger.debug(
            "EXIT   #%d %s @ ₹%.2f → net ₹%.0f (%+.2f%%) %s",
            trade.trade_id, trade.symbol, exit_eff,
            net_pnl, ret_pct * 100, reason.value,
        )
        return trade

    def _mtm(
        self,
        open_trades:  List[Trade],
        bar_date:     date,
        price_index:  PriceIndex,
    ) -> float:
        """Mark-to-market: sum current market value of all open positions."""
        total = 0.0
        for t in open_trades:
            p = price_index.get((t.symbol, bar_date))
            total += (p * t.shares) if p is not None else t.capital_allocated
        return total

    def _compute_allocation(self, cash: float) -> float:
        if self._cfg.capital_per_trade is not None:
            return self._cfg.capital_per_trade
        return cash * self._cfg.position_size_pct

    def _build_price_index(self, price_df: pd.DataFrame) -> PriceIndex:
        """Build a (SYMBOL, date) → close_price lookup from the DataFrame."""
        index: PriceIndex = {}
        for col in price_df.columns:
            if not col.endswith("_close"):
                continue
            sym = col[: -len("_close")].upper()
            for ts, val in price_df[col].items():
                if pd.notna(val):
                    d = ts.date() if hasattr(ts, "date") else ts
                    index[(sym, d)] = float(val)
        logger.debug("Price index: %d entries", len(index))
        return index

    def _validate_config(self) -> None:
        c = self._cfg
        if c.initial_capital <= 0:
            raise ConfigurationError("initial_capital must be > 0")
        if not (0 < c.entry_bullish_threshold < 1):
            raise ConfigurationError("entry_bullish_threshold must be in (0,1)")
        if c.hold_days < 1:
            raise ConfigurationError("hold_days must be >= 1")
        if c.capital_per_trade is not None and c.capital_per_trade > c.initial_capital:
            raise ConfigurationError("capital_per_trade cannot exceed initial_capital")


# ── Module-level pure functions ───────────────────────────────────────────────

def _normalise_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)
    return out.sort_index()


def _filter_signals(
    signals: List[SignalRecord],
    symbols: Optional[List[str]],
) -> List[SignalRecord]:
    if symbols is None:
        return signals
    upper = {s.upper() for s in symbols}
    return [s for s in signals if s.symbol.upper() in upper]


def _next_bar(current: date, bar_dates: List[date]) -> Optional[date]:
    try:
        idx = bar_dates.index(current)
        return bar_dates[idx + 1] if idx + 1 < len(bar_dates) else None
    except ValueError:
        return None


def _nth_bar_after(start: date, n: int, bar_dates: List[date]) -> Optional[date]:
    try:
        idx = bar_dates.index(start)
        target = idx + n
        return bar_dates[target] if target < len(bar_dates) else bar_dates[-1]
    except ValueError:
        return None


def _nearby_price(
    symbol:      str,
    target:      date,
    price_index: PriceIndex,
) -> Tuple[Optional[float], date]:
    for delta in range(1, 6):
        for d in [target + timedelta(days=delta), target - timedelta(days=delta)]:
            p = price_index.get((symbol.upper(), d))
            if p is not None:
                return p, d
    return None, target


def _build_equity_curve(snapshots: List[PortfolioSnapshot]) -> pd.DataFrame:
    rows = [
        {
            "date":           s.date,
            "equity":         s.total_equity,
            "cash":           s.cash,
            "open_value":     s.open_positions_value,
            "open_trades":    s.open_trades_count,
            "daily_pnl":      s.daily_pnl,
            "cumulative_pnl": s.cumulative_pnl,
        }
        for s in snapshots
    ]
    df = pd.DataFrame(rows)
    if not df.empty:
        peak = df["equity"].cummax()
        df["drawdown_pct"] = (df["equity"] - peak) / peak * 100
    return df


def _compute_daily_returns(equity_curve: pd.DataFrame) -> pd.Series:
    eq = equity_curve["equity"]
    if len(eq) < 2:
        return pd.Series(dtype=float)
    rets = eq.pct_change().fillna(0.0)
    rets.index = equity_curve["date"].values
    return rets
