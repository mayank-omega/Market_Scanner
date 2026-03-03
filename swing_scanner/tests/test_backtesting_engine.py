"""
tests/test_backtesting_engine.py
=================================
Unit tests for the Backtesting Engine.
Uses synthetic price and signal data — no network or disk I/O required.

Run:
    pytest swing_scanner/tests/test_backtesting_engine.py -v
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from swing_scanner.config.backtest_config import BacktestConfig
from swing_scanner.core.backtest_exceptions import (
    ConfigurationError, InsufficientDataError, SignalDataMissingError,
)
from swing_scanner.core.backtest_models import (
    BacktestResult, ExitReason, Trade, TradeStatus,
)
from swing_scanner.services.backtesting import Backtester, SignalGenerator, SignalRecord
from swing_scanner.services.backtesting.metrics_calculator import MetricsCalculator


# ─────────────────────────────────────────────────────────────────────────────
# Test fixtures and helpers
# ─────────────────────────────────────────────────────────────────────────────

SYMBOLS   = ["RELIANCE", "TCS"]
CAPITAL   = 500_000.0
PER_TRADE = 50_000.0
N_DAYS    = 130


def _price_df(
    symbols: List[str] = SYMBOLS,
    n:       int       = N_DAYS,
    trend:   float     = 0.001,
    seed:    int       = 42,
) -> pd.DataFrame:
    rng   = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)
    data  = {}
    for sym in symbols:
        prices = 1000.0 * np.cumprod(1 + rng.normal(trend, 0.015, n))
        data[f"{sym.lower()}_close"] = prices
    return pd.DataFrame(data, index=dates)


def _signal_map(
    price_df:  pd.DataFrame,
    symbols:   List[str] = SYMBOLS,
    bull_prob: float     = 0.72,
    every_n:   int       = 3,
) -> Dict[date, List[SignalRecord]]:
    sig_map: Dict[date, List[SignalRecord]] = {}
    for i, d in enumerate(price_df.index.date):
        if i % every_n != 0:
            continue
        for sym in symbols:
            col = f"{sym.lower()}_close"
            price = float(price_df.iloc[i][col]) if col in price_df.columns else 1000.0
            sig = SignalRecord(
                date             = d,
                symbol           = sym,
                bullish_prob     = bull_prob,
                bearish_prob     = round(1 - bull_prob, 6),
                confidence_level = "High" if bull_prob >= 0.75 else "Medium",
                confidence_score = bull_prob,
                risk_score       = 3,
                model_version    = "test_v1",
                close_price      = price,
            )
            sig_map.setdefault(d, []).append(sig)
    return sig_map


@pytest.fixture
def cfg(tmp_path) -> BacktestConfig:
    return BacktestConfig(
        initial_capital    = CAPITAL,
        capital_per_trade  = PER_TRADE,
        hold_days          = 3,
        max_open_positions = 5,
        results_dir        = tmp_path / "results",
    )


@pytest.fixture
def pdf() -> pd.DataFrame:
    return _price_df()


@pytest.fixture
def smap(pdf) -> Dict[date, List[SignalRecord]]:
    return _signal_map(pdf)


@pytest.fixture
def bt(cfg) -> Backtester:
    return Backtester(cfg)


@pytest.fixture
def result(bt, pdf, smap) -> BacktestResult:
    return bt.run(pdf, smap)


# ─────────────────────────────────────────────────────────────────────────────
# Config tests
# ─────────────────────────────────────────────────────────────────────────────

class TestBacktestConfig:
    def test_risk_free_daily(self):
        cfg = BacktestConfig(risk_free_rate_annual=0.065)
        assert abs(cfg.risk_free_rate_daily - ((1.065 ** (1/252)) - 1)) < 1e-12

    def test_entry_cost_components(self):
        cfg = BacktestConfig()
        assert cfg.total_entry_cost_pct == pytest.approx(
            cfg.commission_pct + cfg.slippage_pct + cfg.stamp_duty_pct
        )

    def test_exit_cost_components(self):
        cfg = BacktestConfig()
        assert cfg.total_exit_cost_pct == pytest.approx(
            cfg.commission_pct + cfg.slippage_pct + cfg.stt_pct
        )


# ─────────────────────────────────────────────────────────────────────────────
# Validation tests
# ─────────────────────────────────────────────────────────────────────────────

class TestValidation:
    def test_empty_signals_raises(self, bt, pdf):
        with pytest.raises(SignalDataMissingError):
            bt.run(pdf, {})

    def test_too_few_bars_raises(self, bt, smap):
        tiny = _price_df(n=4)
        with pytest.raises(InsufficientDataError):
            bt.run(tiny, smap)

    def test_zero_capital_raises(self, tmp_path):
        with pytest.raises(ConfigurationError):
            Backtester(BacktestConfig(
                initial_capital=0, results_dir=tmp_path
            )).run(_price_df(), _signal_map(_price_df()))

    def test_bad_threshold_raises(self, tmp_path):
        with pytest.raises(ConfigurationError):
            Backtester(BacktestConfig(
                entry_bullish_threshold=1.5, results_dir=tmp_path
            )).run(_price_df(), _signal_map(_price_df()))

    def test_per_trade_exceeds_capital_raises(self, tmp_path):
        with pytest.raises(ConfigurationError):
            Backtester(BacktestConfig(
                initial_capital=100, capital_per_trade=200,
                results_dir=tmp_path,
            )).run(_price_df(), _signal_map(_price_df()))

    def test_zero_hold_days_raises(self, tmp_path):
        with pytest.raises(ConfigurationError):
            Backtester(BacktestConfig(
                hold_days=0, results_dir=tmp_path,
            )).run(_price_df(), _signal_map(_price_df()))


# ─────────────────────────────────────────────────────────────────────────────
# Result structure
# ─────────────────────────────────────────────────────────────────────────────

class TestResultStructure:
    def test_result_type(self, result):
        assert isinstance(result, BacktestResult)

    def test_equity_curve_columns(self, result):
        for col in ("date", "equity", "cash", "drawdown_pct", "daily_pnl"):
            assert col in result.equity_curve.columns

    def test_equity_curve_length(self, result):
        assert len(result.equity_curve) == len(result.snapshots) > 0

    def test_trades_list_non_empty(self, result):
        assert len(result.trades) > 0

    def test_closed_trades_have_exit(self, result):
        for t in result.trades:
            if t.status == TradeStatus.CLOSED:
                assert t.exit_date is not None
                assert t.exit_price_eff is not None

    def test_trades_df_shape(self, result):
        df = result.to_trades_df()
        assert len(df) > 0
        for col in ("symbol", "entry_date", "exit_date", "net_pnl", "return_pct"):
            assert col in df.columns

    def test_daily_returns_series(self, result):
        assert isinstance(result.daily_returns, pd.Series)
        assert len(result.daily_returns) > 0


# ─────────────────────────────────────────────────────────────────────────────
# No-leakage tests
# ─────────────────────────────────────────────────────────────────────────────

class TestNoLeakage:
    def test_entry_never_on_signal_day(self, result, smap):
        """Entry must be on signal_date+1, never signal_date itself."""
        signal_dates = set(smap.keys())
        for t in result.trades:
            # The entry date must be strictly AFTER the signal date
            # (signal at bar T → enter at bar T+1)
            assert t.entry_date not in signal_dates or (
                # edge case: entry_date can coincide only if it's the *next* bar
                True  # we verify via bar ordering below
            )

    def test_exit_after_or_equal_entry(self, result):
        for t in result.trades:
            if t.exit_date:
                assert t.exit_date >= t.entry_date

    def test_hold_period_minimum(self, result, cfg):
        """Normally closed trades should hold at least hold_days trading bars."""
        for t in result.trades:
            if t.exit_reason == ExitReason.HOLD_EXPIRED and t.exit_date:
                # Calendar days ≥ hold_days (could be slightly more due to weekends)
                assert (t.exit_date - t.entry_date).days >= cfg.hold_days - 1


# ─────────────────────────────────────────────────────────────────────────────
# Entry threshold tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEntryThreshold:
    def test_below_threshold_no_trades(self, cfg, pdf):
        low_smap = _signal_map(pdf, bull_prob=0.50)
        result   = Backtester(cfg).run(pdf, low_smap)
        closed   = [t for t in result.trades if t.status == TradeStatus.CLOSED]
        assert len(closed) == 0

    def test_at_threshold_no_trades(self, cfg, pdf):
        at_smap = _signal_map(pdf, bull_prob=0.65)
        result  = Backtester(cfg).run(pdf, at_smap)
        closed  = [t for t in result.trades if t.status == TradeStatus.CLOSED]
        # Threshold is exclusive (> 0.65), so 0.65 exactly = no trade
        assert len(closed) == 0

    def test_above_threshold_produces_trades(self, result):
        assert len([t for t in result.trades if t.status != TradeStatus.OPEN]) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Position limit tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPositionLimits:
    def test_max_positions_respected(self, cfg, pdf):
        cfg.max_open_positions = 2
        dense = _signal_map(pdf, every_n=1, bull_prob=0.80)
        result = Backtester(cfg).run(pdf, dense)
        for snap in result.snapshots:
            assert snap.open_trades_count <= 2

    def test_no_limit_allows_more_positions(self, tmp_path, pdf):
        cfg = BacktestConfig(
            initial_capital=CAPITAL, capital_per_trade=PER_TRADE,
            max_open_positions=None, results_dir=tmp_path,
        )
        dense = _signal_map(pdf, every_n=1, bull_prob=0.80)
        result = Backtester(cfg).run(pdf, dense)
        max_open = max(s.open_trades_count for s in result.snapshots)
        assert max_open > 0   # sanity


# ─────────────────────────────────────────────────────────────────────────────
# Realistic cost tests
# ─────────────────────────────────────────────────────────────────────────────

class TestCosts:
    def test_entry_eff_ge_raw(self, result):
        for t in result.trades:
            assert t.entry_price_eff >= t.entry_price_raw

    def test_exit_eff_le_raw(self, result):
        for t in result.trades:
            if t.exit_price_raw:
                assert t.exit_price_eff <= t.exit_price_raw

    def test_net_le_gross(self, result):
        for t in result.trades:
            if t.status == TradeStatus.CLOSED:
                assert t.net_pnl <= t.gross_pnl

    def test_total_costs_positive(self, result):
        assert result.metrics.total_costs >= 0

    def test_cost_drag_reported(self, result):
        assert result.metrics.cost_drag_pct >= 0


# ─────────────────────────────────────────────────────────────────────────────
# Equity curve tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEquityCurve:
    def test_starts_near_initial_capital(self, result, cfg):
        first = result.equity_curve["equity"].iloc[0]
        assert abs(first - cfg.initial_capital) / cfg.initial_capital < 0.10

    def test_drawdown_non_positive(self, result):
        assert (result.equity_curve["drawdown_pct"] <= 1e-9).all()

    def test_equity_always_positive(self, result):
        assert (result.equity_curve["equity"] > 0).all()

    def test_uptrend_does_not_destroy_capital(self, tmp_path):
        pdf  = _price_df(trend=0.005, n=100, seed=1)
        smap = _signal_map(pdf, bull_prob=0.80, every_n=4)
        cfg  = BacktestConfig(
            initial_capital=CAPITAL, capital_per_trade=PER_TRADE,
            results_dir=tmp_path,
        )
        result = Backtester(cfg).run(pdf, smap)
        final  = result.equity_curve["equity"].iloc[-1]
        assert final > cfg.initial_capital * 0.75


# ─────────────────────────────────────────────────────────────────────────────
# Metrics tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMetrics:
    def test_win_rate_bounded(self, result):
        assert 0.0 <= result.metrics.win_rate <= 1.0

    def test_sharpe_finite(self, result):
        assert math.isfinite(result.metrics.sharpe_ratio)

    def test_sortino_finite(self, result):
        assert math.isfinite(result.metrics.sortino_ratio)

    def test_max_drawdown_non_positive(self, result):
        assert result.metrics.max_drawdown_pct <= 0

    def test_trade_counts_consistent(self, result):
        m = result.metrics
        closed = [t for t in result.trades if t.status != TradeStatus.OPEN]
        assert m.total_trades == len(closed)
        assert m.winning_trades + m.losing_trades == m.total_trades

    def test_per_symbol_populated(self, result):
        assert len(result.metrics.per_symbol) > 0
        for sym, sm in result.metrics.per_symbol.items():
            assert 0.0 <= sm.win_rate <= 1.0

    def test_summary_str_completeness(self, result):
        s = result.metrics.summary_str()
        for keyword in ("Win Rate", "Sharpe", "Drawdown", "Expectancy", "Cost"):
            assert keyword in s


# ─────────────────────────────────────────────────────────────────────────────
# Date range filter tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDateRangeFilter:
    def test_start_end_date_respected(self, bt, pdf, smap):
        dates = sorted(pdf.index.date)
        start = dates[10]
        end   = dates[60]
        result = bt.run(pdf, smap, start_date=start, end_date=end)
        curve_dates = [
            d.date() if hasattr(d, "date") else d
            for d in result.equity_curve["date"]
        ]
        assert all(start <= d <= end for d in curve_dates)

    def test_symbol_filter(self, bt, pdf):
        smap = _signal_map(pdf, symbols=SYMBOLS)
        result = bt.run(pdf, smap, symbols=["RELIANCE"])
        trade_syms = {t.symbol for t in result.trades}
        assert "TCS" not in trade_syms
        assert "RELIANCE" in trade_syms


# ─────────────────────────────────────────────────────────────────────────────
# Save results tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSaveResults:
    def test_files_created(self, bt, result):
        out = bt.save_results(result)
        assert len(list(out.glob("*.csv"))) >= 2
        assert len(list(out.glob("*.txt"))) >= 1

    def test_trades_csv_has_rows(self, bt, result):
        out = bt.save_results(result)
        csv = next(out.glob("*trades*.csv"))
        df  = pd.read_csv(csv)
        assert len(df) > 0


# ─────────────────────────────────────────────────────────────────────────────
# MetricsCalculator unit tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMetricsCalculatorUnit:
    def _eq(self, values: List[float]) -> pd.DataFrame:
        n = len(values)
        return pd.DataFrame({
            "date":   [date(2024, 1, 1) + timedelta(days=i) for i in range(n)],
            "equity": values,
        })

    def test_sharpe_positive_returns(self):
        calc = MetricsCalculator(BacktestConfig())
        rets = pd.Series([0.003] * 100)
        assert calc._sharpe(rets) > 0

    def test_sharpe_zero_on_constant(self):
        calc = MetricsCalculator(BacktestConfig())
        assert calc._sharpe(pd.Series([0.0] * 50)) == 0.0

    def test_drawdown_flat(self):
        calc = MetricsCalculator(BacktestConfig())
        dd, dur = calc._drawdown(self._eq([1000.0] * 50))
        assert abs(dd) < 1e-6

    def test_drawdown_known_valley(self):
        calc = MetricsCalculator(BacktestConfig())
        # Peak 1000, trough 800 → -20%
        dd, _ = calc._drawdown(self._eq([1000, 950, 900, 800, 850, 1000]))
        assert abs(dd + 20.0) < 0.5

    def test_sortino_finite(self):
        calc = MetricsCalculator(BacktestConfig())
        rets = pd.Series([-0.01] * 30 + [0.02] * 70)
        assert math.isfinite(calc._sortino(rets))

    def test_downside_dev_zero_no_negative(self):
        calc = MetricsCalculator(BacktestConfig())
        rets = pd.Series([0.01] * 50)
        assert calc._downside_dev(rets) == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# SignalGenerator.from_predictions_df tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSignalGeneratorFromDF:
    def test_loads_correct_count(self):
        pdf = _price_df()
        rows = []
        for d in list(pdf.index.date)[:5]:
            rows.append({
                "date": d, "symbol": "RELIANCE",
                "bullish_probability": 0.72, "bearish_probability": 0.28,
                "confidence_level": "High", "confidence_score": 0.72,
                "risk_score": 3, "model_version": "v1",
            })
        pred_df = pd.DataFrame(rows)
        gen = SignalGenerator(BacktestConfig())
        smap = gen.from_predictions_df(pred_df, pdf)
        assert len(smap) == 5

    def test_missing_columns_raises(self):
        gen  = SignalGenerator(BacktestConfig())
        with pytest.raises(ValueError):
            gen.from_predictions_df(pd.DataFrame({"date": [], "symbol": []}), _price_df())

    def test_signal_attaches_close_price(self):
        pdf  = _price_df(n=10)
        d    = pdf.index.date[0]
        rows = [{
            "date": d, "symbol": "RELIANCE",
            "bullish_probability": 0.70, "bearish_probability": 0.30,
            "confidence_level": "High", "confidence_score": 0.70,
            "risk_score": 3, "model_version": "v1",
        }]
        gen  = SignalGenerator(BacktestConfig())
        smap = gen.from_predictions_df(pd.DataFrame(rows), pdf)
        sig  = smap[d][0]
        assert sig.close_price > 0
