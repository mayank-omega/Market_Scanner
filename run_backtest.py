"""
run_backtest.py
===============
Full integration backtest using real NSE data from the existing pipeline.

Runs Layer 2 (Ingestion) → Layer 3 (Features) → Walk-forward signals
→ Backtester → prints full performance report.

Run:
    python run_backtest.py
"""

from __future__ import annotations

import logging
import pathlib
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("run_backtest")


def main() -> int:
    logger.info("=" * 65)
    logger.info("NSE Swing Backtester — Full Pipeline Run")
    logger.info("=" * 65)

    # ── Layer 2: Ingest 5 years of NSE data ───────────────────────────────
    from swing_scanner.config.settings import AppConfig
    from swing_scanner.services.ingestion.pipeline import IngestionPipeline
    from swing_scanner.services.features.feature_builder import FeatureBuilder
    from swing_scanner.config.backtest_config import BacktestConfig
    from swing_scanner.services.backtesting import Backtester, SignalGenerator

    config   = AppConfig()
    pipeline = IngestionPipeline(config)
    ingested = pipeline.run()
    logger.info("Ingestion: %d rows × %d cols", *ingested.feature_df.shape
                if hasattr(ingested, "feature_df") else (ingested.unified_df.shape))

    # ── Layer 3: Feature engineering ──────────────────────────────────────
    builder    = FeatureBuilder(config)
    feat_result = builder.build(ingested.unified_df
                                if hasattr(ingested, "unified_df")
                                else ingested.feature_df)
    feature_df  = feat_result.feature_df
    symbols     = feat_result.symbols_processed
    logger.info(
        "Features: %d rows × %d cols | %d symbols",
        *feature_df.shape, len(symbols),
    )

    # ── Walk-forward signal generation ────────────────────────────────────
    bt_cfg = BacktestConfig(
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
        results_dir              = pathlib.Path("backtest_results"),
    )

    gen        = SignalGenerator(bt_cfg)
    signal_map = gen.from_feature_df(
        feature_df     = feature_df,
        symbols        = symbols[:5],   # start with 5 symbols for speed
        min_train_rows = 120,
    )
    total_signals = sum(len(v) for v in signal_map.values())
    logger.info("Walk-forward signals: %d across %d dates", total_signals, len(signal_map))

    if total_signals == 0:
        logger.error("No signals generated — check data range or min_train_rows")
        return 1

    # ── Run backtest ───────────────────────────────────────────────────────
    bt     = Backtester(bt_cfg)
    result = bt.run(feature_df, signal_map, symbols=symbols[:5])

    # ── Print results ──────────────────────────────────────────────────────
    print()
    print(result.metrics.summary_str())
    print()

    # Per-symbol
    print(f"{'Symbol':<14} {'Trades':>7} {'WinRate':>9} {'AvgRet%':>9} {'TotalPnL':>12}")
    print("-" * 56)
    for sym, sm in sorted(result.metrics.per_symbol.items()):
        print(f"{sym:<14} {sm.trades:>7} {sm.win_rate:>9.1%} "
              f"{sm.avg_return:>9.3f}% ₹{sm.total_pnl:>10,.0f}")

    # Save
    out_dir = bt.save_results(result, prefix="nse_live")
    logger.info("Results saved to %s", out_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())
