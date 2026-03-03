"""
verify_backtest.py
==================
End-to-end smoke test for the Backtesting Engine.

Uses synthetic NSE-style price data and pre-computed signals.
No real network access required.

Run:
    python verify_backtest.py
"""

from __future__ import annotations

import logging
import sys
from datetime import date, timedelta
from typing import Dict, List

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("verify_backtest")


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic data generators
# ─────────────────────────────────────────────────────────────────────────────

def make_price_df(
    symbols: List[str],
    n_days:  int   = 500,
    seed:    int   = 42,
) -> pd.DataFrame:
    """Generate realistic NSE-style OHLCV data with trend + volatility regime."""
    rng   = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days, freq="B")
    data: Dict[str, np.ndarray] = {}

    # Macro context columns (required by FeatureBuilder contract)
    sp500_ret = rng.normal(0.0003, 0.012, n_days)
    data["sp500_close"]              = 4000 * np.cumprod(1 + sp500_ret)
    data["sp500_daily_return"]       = sp500_ret
    data["crude_oil_close"]          = 80 * np.cumprod(1 + rng.normal(0.0001, 0.018, n_days))
    data["crude_oil_daily_return"]   = rng.normal(0.0001, 0.018, n_days)
    data["usdinr_close"]             = 82 + rng.normal(0, 0.3, n_days).cumsum()
    data["usdinr_daily_return"]      = rng.normal(0.0001, 0.003, n_days)
    data["india_vix_close"]          = np.abs(15 + rng.normal(0, 3, n_days).cumsum())
    data["india_vix_daily_return"]   = rng.normal(0, 0.05, n_days)
    data["india_vix_zscore"]         = rng.normal(0, 1, n_days)
    data["nifty50_close"]            = 17000 * np.cumprod(1 + rng.normal(0.0003, 0.01, n_days))
    data["nifty50_daily_return"]     = rng.normal(0.0003, 0.01, n_days)
    data["global_market_bias"]       = rng.uniform(-0.5, 0.5, n_days)

    for i, sym in enumerate(symbols):
        sl = sym.lower()
        # Each symbol gets a unique trend and vol regime
        trend    = 0.0003 + i * 0.0001
        vol      = 0.012  + i * 0.002
        close    = (1500 + i * 300) * np.cumprod(1 + rng.normal(trend, vol, n_days))
        ret_arr  = np.diff(close, prepend=close[0]) / close

        data[f"{sl}_close"]  = close
        data[f"{sl}_open"]   = close * rng.uniform(0.995, 1.005, n_days)
        data[f"{sl}_high"]   = close * rng.uniform(1.001, 1.020, n_days)
        data[f"{sl}_low"]    = close * rng.uniform(0.980, 0.999, n_days)
        data[f"{sl}_volume"] = rng.integers(500_000, 5_000_000, n_days).astype(float)

        # Feature columns (as produced by FeatureBuilder)
        data[f"{sl}_rsi_14"]               = rng.uniform(25, 75, n_days)
        data[f"{sl}_macd_12_26"]           = rng.normal(0, 5, n_days)
        data[f"{sl}_macd_signal_9"]        = rng.normal(0, 4, n_days)
        data[f"{sl}_macd_hist_12_26_9"]    = rng.normal(0, 2, n_days)
        data[f"{sl}_atr_14"]               = rng.uniform(10, 60, n_days)
        data[f"{sl}_momentum_3"]           = rng.normal(0, 2, n_days)
        data[f"{sl}_momentum_5"]           = rng.normal(0, 3, n_days)
        data[f"{sl}_volume_spike_20"]      = rng.uniform(0.5, 2.5, n_days)
        data[f"{sl}_volatility_score"]     = rng.uniform(0.1, 0.9, n_days)
        data[f"{sl}_trend_strength"]       = rng.uniform(0.1, 0.9, n_days)

    return pd.DataFrame(data, index=dates)


def make_signal_map(
    price_df:      pd.DataFrame,
    symbols:       List[str],
    entry_days:    int   = 3,   # signal every N bars
    bull_prob_min: float = 0.60,
    bull_prob_max: float = 0.88,
    seed:          int   = 99,
) -> Dict:
    """Generate realistic-looking signals at varying probability levels."""
    from swing_scanner.services.backtesting.signal_generator import SignalRecord

    rng       = np.random.default_rng(seed)
    sig_map   = {}
    bar_dates = list(price_df.index.date)

    conf_levels = {
        (0.75, 1.00): "High",
        (0.65, 0.75): "Medium",
        (0.00, 0.65): "Low",
    }

    def _conf(p):
        if p >= 0.75: return "High"
        if p >= 0.65: return "Medium"
        return "Low"

    for i, d in enumerate(bar_dates):
        if i % entry_days != 0:
            continue
        for sym in symbols:
            col   = f"{sym.lower()}_close"
            ts    = pd.Timestamp(d)
            price = float(price_df.loc[ts, col]) if ts in price_df.index else 1500.0

            bull = float(rng.uniform(bull_prob_min, bull_prob_max))
            bear = round(1.0 - bull, 6)
            conf = _conf(bull)

            sig = SignalRecord(
                date             = d,
                symbol           = sym,
                bullish_prob     = bull,
                bearish_prob     = bear,
                confidence_level = conf,
                confidence_score = bull,
                risk_score       = max(1, min(10, int((1 - bull) * 10 * 2))),
                model_version    = f"wf_{d.isoformat()}",
                close_price      = price,
            )
            if d not in sig_map:
                sig_map[d] = []
            sig_map[d].append(sig)

    return sig_map


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    logger.info("=" * 65)
    logger.info("Backtesting Engine — Smoke Test")
    logger.info("=" * 65)

    # ── Imports ────────────────────────────────────────────────────────────
    try:
        from swing_scanner.config.backtest_config import BacktestConfig
        from swing_scanner.services.backtesting import Backtester
    except ImportError as exc:
        logger.error("Import failed: %s", exc)
        return 1
    logger.info("[✓] Imports OK")

    # ── Synthetic data ─────────────────────────────────────────────────────
    SYMBOLS = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "WIPRO",
               "AXISBANK", "MARUTI", "NTPC", "SBIN", "TITAN"]

    price_df   = make_price_df(SYMBOLS, n_days=500)
    signal_map = make_signal_map(price_df, SYMBOLS, entry_days=3,
                                  bull_prob_min=0.60, bull_prob_max=0.88)

    total_signals = sum(len(v) for v in signal_map.values())
    logger.info(
        "[✓] Synthetic data: %d bars × %d symbols | %d signals",
        len(price_df), len(SYMBOLS), total_signals,
    )

    # ── Config ─────────────────────────────────────────────────────────────
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = BacktestConfig(
            initial_capital          = 1_000_000.0,
            capital_per_trade        = 50_000.0,
            max_open_positions       = 10,
            entry_bullish_threshold  = 0.65,
            hold_days                = 3,
            commission_pct           = 0.0005,
            slippage_pct             = 0.0005,
            stt_pct                  = 0.001,
            stamp_duty_pct           = 0.00015,
            risk_free_rate_annual    = 0.065,
            results_dir              = pathlib.Path(tmpdir) / "results",
        )

        bt     = Backtester(cfg)
        result = bt.run(price_df, signal_map, symbols=SYMBOLS)

    logger.info("[✓] Backtest simulation complete")

    # ── Print full summary ─────────────────────────────────────────────────
    print()
    print(result.metrics.summary_str())
    print()

    # ── Equity curve sample ────────────────────────────────────────────────
    eq = result.equity_curve
    logger.info("── Equity Curve (first 5 rows) ───────────────────────────────")
    print(eq[["date", "equity", "cash", "drawdown_pct"]].head().to_string(index=False))
    print()

    logger.info("── Equity Curve (last 5 rows) ────────────────────────────────")
    print(eq[["date", "equity", "cash", "drawdown_pct"]].tail().to_string(index=False))
    print()

    # ── Per-symbol breakdown ───────────────────────────────────────────────
    logger.info("── Per-Symbol Breakdown ──────────────────────────────────────")
    print(f"{'Symbol':<14} {'Trades':>7} {'Wins':>6} {'Win%':>8} {'AvgRet%':>9} {'TotalPnL':>12}")
    print("-" * 60)
    for sym, sm in sorted(result.metrics.per_symbol.items()):
        print(f"{sym:<14} {sm.trades:>7} {sm.wins:>6} "
              f"{sm.win_rate:>8.1%} {sm.avg_return:>9.3f}% "
              f"₹{sm.total_pnl:>10,.0f}")
    print()

    # ── Confidence tier breakdown ──────────────────────────────────────────
    m = result.metrics
    logger.info("── Confidence Tier Accuracy ──────────────────────────────────")
    print(f"  High   confidence: {m.high_conf_win_rate:.2%}  (n={m.high_conf_trades})")
    print(f"  Medium confidence: {m.medium_conf_win_rate:.2%}  (n={m.medium_conf_trades})")
    print(f"  Low    confidence: {m.low_conf_win_rate:.2%}  (n={m.low_conf_trades})")
    print()

    # ── Sample trades ──────────────────────────────────────────────────────
    trades_df = result.to_trades_df()
    logger.info("── Sample Trades (first 10) ──────────────────────────────────")
    cols = ["trade_id", "symbol", "entry_date", "exit_date",
            "return_pct", "net_pnl", "confidence_level", "is_winner"]
    print(trades_df[cols].head(10).to_string(index=False))
    print()

    # ── Threshold sensitivity analysis ────────────────────────────────────
    logger.info("── Threshold Sensitivity Analysis ────────────────────────────")
    print(f"{'Threshold':>12} {'Trades':>8} {'WinRate':>10} {'Return%':>10} {'Sharpe':>8}")
    print("-" * 55)

    import tempfile, pathlib
    for thresh in [0.60, 0.65, 0.70, 0.75, 0.80]:
        with tempfile.TemporaryDirectory() as tmpdir2:
            cfg_t = BacktestConfig(
                initial_capital         = 1_000_000.0,
                capital_per_trade       = 50_000.0,
                entry_bullish_threshold = thresh,
                hold_days               = 3,
                results_dir             = pathlib.Path(tmpdir2),
            )
            r_t = Backtester(cfg_t).run(price_df, signal_map, symbols=SYMBOLS)
            mt  = r_t.metrics
            print(f"{thresh:>12.0%} {mt.total_trades:>8} "
                  f"{mt.win_rate:>10.2%} {mt.total_return_pct:>+10.2f}% "
                  f"{mt.sharpe_ratio:>8.2f}")

    print()

    # ── Hold period sensitivity analysis ──────────────────────────────────
    logger.info("── Hold Period Sensitivity Analysis ──────────────────────────")
    print(f"{'Hold Days':>10} {'Trades':>8} {'WinRate':>10} {'Return%':>10} {'MaxDD%':>9}")
    print("-" * 52)

    for hold in [1, 2, 3, 5, 7]:
        with tempfile.TemporaryDirectory() as tmpdir3:
            cfg_h = BacktestConfig(
                initial_capital         = 1_000_000.0,
                capital_per_trade       = 50_000.0,
                entry_bullish_threshold = 0.65,
                hold_days               = hold,
                results_dir             = pathlib.Path(tmpdir3),
            )
            r_h = Backtester(cfg_h).run(price_df, signal_map, symbols=SYMBOLS)
            mh  = r_h.metrics
            print(f"{hold:>10} {mh.total_trades:>8} "
                  f"{mh.win_rate:>10.2%} {mh.total_return_pct:>+10.2f}% "
                  f"{mh.max_drawdown_pct:>9.2f}%")

    print()
    logger.info("=" * 65)
    logger.info("Backtesting Engine smoke test PASSED ✓")
    logger.info("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(main())
