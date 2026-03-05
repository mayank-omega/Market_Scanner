"""
main.py
=======
Single entry point for the AI Swing Market Scanner.

Usage
-----
  # Start the FastAPI server (default)
  python main.py

  # Run a specific pipeline stage
  python main.py ingest
  python main.py train
  python main.py backtest
  python main.py evaluate
  python main.py scan              # single orchestrator run (all symbols)
  python main.py scan RELIANCE     # single symbol

  # Health check
  python main.py health

  # Run all tests
  python main.py test
"""
from __future__ import annotations

import sys
import logging

# In main() — prevent duplicate handlers
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# ── Bootstrap logging before any project imports ──────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("main")

# ── Command registry ──────────────────────────────────────────────────────
COMMANDS = {
    "serve":    "Start the FastAPI server (default)",
    "ingest":   "Fetch market data + run feature engineering",
    "train":    "Train ML models on latest feature data",
    "backtest": "Run backtesting engine on trained models",
    "evaluate": "Store and evaluate predictions in the database",
    "scan":     "Run full orchestrator scan across all symbols",
    "health":   "Run system health check",
    "test":     "Run the test suite",
}


# ─────────────────────────────────────────────────────────────────────────
# Commands
# ─────────────────────────────────────────────────────────────────────────

def cmd_serve() -> None:
    """Start the FastAPI server via uvicorn."""
    try:
        import uvicorn
    except ImportError:
        logger.error("uvicorn not installed. Run: pip install uvicorn")
        sys.exit(1)

    logger.info("Starting FastAPI server on http://0.0.0.0:8000")
    uvicorn.run(
        "swing_scanner.api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )


def cmd_ingest() -> None:
    """Run Layer 2 (ingestion) + Layer 3 (feature engineering)."""
    from swing_scanner.config.settings import app_config
    from swing_scanner.api.services.data_pipeline import DataPipeline

    logger.info("=== INGESTION PIPELINE ===")
    pipeline = DataPipeline(config=app_config)
    df = pipeline.get_feature_df(force_refresh=True)
    logger.info("Ingestion complete — feature_df shape: %s", df.shape)


# cmd_train() with:
def cmd_train() -> None:
    from swing_scanner.config.settings import app_config
    from swing_scanner.config.ml_settings import MLConfig
    from swing_scanner.api.services.data_pipeline import DataPipeline
    from swing_scanner.services.ml.trainer import ModelTrainer

    logger.info("=== ML TRAINING ===")

    # Step 1: fetch feature data (Layer 2+3)
    logger.info("Fetching feature data...")
    pipeline   = DataPipeline(config=app_config)
    feature_df = pipeline.get_feature_df(force_refresh=False)
    logger.info("Feature data ready — shape: %s", feature_df.shape)

    # Step 2: derive symbol list from available feature columns
    symbols = list(app_config.symbols.NSE_EQUITIES)

    # Step 3: train
    trainer = ModelTrainer(config=MLConfig())
    results = trainer.train_all(feature_df=feature_df, symbols=symbols)

    # Step 4: summarise
    logger.info("Training complete — %d/%d models trained", len(results), len(symbols))
    for sym, r in sorted(results.items()):
        m = r.metrics
        logger.info(
            "  ✓  %-20s  acc=%.3f  precision=%.3f  recall=%.3f  auc=%.3f",
            sym, m.accuracy, m.precision, m.recall, m.roc_auc,
        )


def cmd_backtest() -> None:
    from datetime import date as date_type
    from pathlib import Path
    import pandas as pd

    from swing_scanner.config.settings import app_config
    from swing_scanner.config.backtest_config import BacktestConfig
    from swing_scanner.config.ml_settings import MLConfig
    from swing_scanner.api.services.data_pipeline import DataPipeline
    from swing_scanner.services.ml.predictor import ModelPredictor
    from swing_scanner.services.backtesting.signal_generator import SignalGenerator
    from swing_scanner.services.backtesting.backtester import Backtester

    logger.info("=== BACKTESTING ===")

    # Step 1 — fetch feature data
    logger.info("Fetching feature data...")
    pipeline   = DataPipeline(config=app_config)
    feature_df = pipeline.get_feature_df(force_refresh=False)
    logger.info("Feature data ready — shape: %s", feature_df.shape)

    # Step 2 — run predictions for all symbols
    logger.info("Running predictions...")
    ml_config = MLConfig()
    predictor = ModelPredictor(config=ml_config)
    symbols   = list(app_config.symbols.NSE_EQUITIES)
    batch     = predictor.predict_all(feature_df=feature_df, symbols=symbols)
    logger.info("Predictions complete — %d symbols", len(batch.predictions))

    # Step 3 — build predictions_df from PredictionBatch
    # from_predictions_df needs: date, symbol, bullish_probability,
    # bearish_probability, confidence_level, confidence_score,
    # risk_score, model_version
    today = date_type.today()
    rows = []
    for p in batch.predictions:
        rows.append({
            "date":                 today,
            "symbol":               p.symbol,
            "bullish_probability":  p.bullish_probability,
            "bearish_probability":  p.bearish_probability,
            "confidence_level":     "High" if p.confidence >= 0.6 else "Medium" if p.confidence >= 0.4 else "Low",
            "confidence_score":     p.confidence,
            "risk_score":           2 if p.confidence >= 0.7 else 3 if p.confidence >= 0.5 else 4,
            "model_version":        p.model_version,
        })
    predictions_df = pd.DataFrame(rows)
    logger.info("Predictions DataFrame — shape: %s", predictions_df.shape)

    # Step 4 — build signal map using walk-forward over full history
    logger.info("Building signal map (walk-forward)...")
    bt_config  = BacktestConfig()
    sig_gen    = SignalGenerator(config=bt_config)

    from datetime import date
    one_year_ago = date(2025, 8, 1)

    # Trim feature_df to last 1 year (keep some history before for min_train_rows)
    feature_df_bt = feature_df[feature_df.index >= str(one_year_ago)]
    signal_map = sig_gen.from_feature_df(
        feature_df=feature_df_bt,
        symbols=symbols,
    )
    logger.info("Signal map built — %d dates with signals", len(signal_map))

    # Step 5 — run backtest
    logger.info("Running backtest simulation...")
    backtester = Backtester(config=bt_config)
    result     = backtester.run(
        price_df=feature_df,
        signal_map=signal_map,
        symbols=[p.symbol for p in batch.predictions],
    )
    logger.info("Backtest complete — %s", result)

    # Save performance cache so /performance API returns real data
    import json, dataclasses
    from datetime import date as _date

    m = result.metrics
    cache = {
        "start_date":             str(m.start_date),
        "end_date":               str(m.end_date),
        "calendar_days":          m.calendar_days,
        "trading_days":           m.trading_days,
        "initial_capital":        m.initial_capital,
        "final_equity":           m.final_equity,
        "total_return_pct":       m.total_return_pct,
        "annualised_return_pct":  m.annualised_return_pct,
        "total_trades":           m.total_trades,
        "winning_trades":         m.winning_trades,
        "losing_trades":          m.losing_trades,
        "win_rate":               m.win_rate,
        "avg_win_pct":            m.avg_win_pct,
        "avg_loss_pct":           m.avg_loss_pct,
        "profit_factor":          m.profit_factor,
        "expectancy_pct":         m.expectancy_pct,
        "avg_hold_days":          m.avg_hold_days,
        "max_drawdown_pct":       m.max_drawdown_pct,
        "sortino_ratio":          m.sortino_ratio,
        "sharpe_ratio":           m.sharpe_ratio,
        "calmar_ratio":           m.calmar_ratio,
        "volatility_annual_pct":  m.volatility_annual_pct,
        "total_costs":            0.0,
        "cost_drag_pct":          0.0,
        "per_symbol":             {},
        "generated_at":           str(m.end_date) + "T00:00:00",
    }

    cache_path = Path("data/performance_cache.json")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(cache, f, indent=2)
    logger.info("Performance cache written → %s", cache_path)


def cmd_evaluate() -> None:
    """Run Layer 5b — store and evaluate predictions."""
    from swing_scanner.config.settings import app_config
    from swing_scanner.services.evaluation.evaluation_service import EvaluationService

    logger.info("=== EVALUATION ===")
    svc    = EvaluationService(config=app_config)
    result = svc.run()
    logger.info("Evaluation complete — %s", result)


def cmd_scan(symbol: str | None = None) -> None:
    """Run the System Orchestrator for one symbol or the full universe."""
    from swing_scanner.config.settings import app_config
    from swing_scanner.orchestrator import SystemOrchestrator

    logger.info("=== ORCHESTRATOR SCAN ===")
    orch = SystemOrchestrator.build(app_config)

    if symbol:
        result = orch.run(symbol)
        d = result.to_dict()
        logger.info("%-20s  %-8s  bull=%.1f%%  conf=%-6s  risk=%d/5  move=%+.2f%%",
            d["stock"], d["direction"],
            d["bullish_probability"] * 100,
            d["confidence"], d["risk_score"],
            d["expected_move_pct"],
        )
        logger.info("Explanation: %s", d["explanation"])
        if not result.success:
            logger.error("FAILED: %s", d["error"])
            sys.exit(1)
    else:
        results = orch.run_batch()
        ok    = sum(1 for r in results if r.success)
        bulls = sum(1 for r in results if r.direction == "BULLISH" and r.success)
        for r in sorted(results, key=lambda x: x.bullish_probability, reverse=True):
            status = "✓" if r.success else "✗"
            logger.info("%s %-20s  %-8s  bull=%.1f%%  conf=%-6s  risk=%d/5",
                status, r.stock, r.direction,
                r.bullish_probability * 100,
                r.confidence, r.risk_score,
            )
        logger.info("Scan complete — %d/%d succeeded  |  %d bullish", ok, len(results), bulls)


def cmd_health() -> None:
    """Run the system health check."""
    # Delegate entirely to health_check.py — no logic duplication here
    logging.root.handlers.clear()
    from health_check import run_health_check
    passed = run_health_check()
    sys.exit(0 if passed else 1)


def cmd_test() -> None:
    """Run the full test suite via pytest."""
    try:
        import pytest
    except ImportError:
        logger.error("pytest not installed. Run: pip install pytest")
        sys.exit(1)

    logger.info("Running test suite...")
    exit_code = pytest.main([
        "swing_scanner/tests/",
        "-v",
        "--tb=short",
        "-q",
    ])
    sys.exit(exit_code)


# ─────────────────────────────────────────────────────────────────────────
# Dispatch
# ─────────────────────────────────────────────────────────────────────────

def _print_help() -> None:
    print("\nAI Swing Market Scanner\n")
    print("Usage:  python main.py [command] [args]\n")
    print("Commands:")
    for cmd, desc in COMMANDS.items():
        print(f"  {cmd:<12} {desc}")
    print()


def main() -> None:
    args    = sys.argv[1:]
    command = args[0].lower() if args else "serve"

    if command in ("-h", "--help", "help"):
        _print_help()
        return

    if command not in COMMANDS:
        logger.error("Unknown command: '%s'", command)
        _print_help()
        sys.exit(1)

    logger.info("Command: %s", command)

    dispatch = {
        "serve":    lambda: cmd_serve(),
        "ingest":   lambda: cmd_ingest(),
        "train":    lambda: cmd_train(),
        "backtest": lambda: cmd_backtest(),
        "evaluate": lambda: cmd_evaluate(),
        "scan":     lambda: cmd_scan(args[1] if len(args) > 1 else None),
        "health":   lambda: cmd_health(),
        "test":     lambda: cmd_test(),
    }
    dispatch[command]()


if __name__ == "__main__":
    main()