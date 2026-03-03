"""
run_ingestion.py
=================
CLI entrypoint for the Data Ingestion Engine.

Usage:
    python run_ingestion.py                        # Full run with default watchlist
    python run_ingestion.py --tickers RELIANCE.NS TCS.NS  # Custom watchlist
    python run_ingestion.py --save                 # Save output as Parquet
    python run_ingestion.py --test                 # Run unit tests and exit

This script is intentionally kept thin — all logic lives in the service layer.
"""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Swing Scanner — Data Ingestion Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_ingestion.py
  python run_ingestion.py --tickers RELIANCE.NS TCS.NS INFY.NS
  python run_ingestion.py --save
  python run_ingestion.py --test
        """,
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        metavar="TICKER",
        help="NSE equity tickers to fetch (e.g. RELIANCE.NS TCS.NS). "
             "Defaults to configured watchlist.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save unified DataFrame as Parquet to data/unified_ohlcv.parquet",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run unit tests and exit",
    )
    return parser.parse_args()


def run_tests() -> None:
    loader = unittest.TestLoader()
    suite = loader.discover("swing_scanner/tests", pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


def main() -> None:
    args = parse_args()

    if args.test:
        run_tests()
        return

    # Lazy imports — only load heavy deps when actually running
    from swing_scanner.config.settings import AppConfig
    from swing_scanner.services.ingestion.pipeline import IngestionPipeline
    from swing_scanner.utils.logger import get_logger

    config = AppConfig()
    logger = get_logger("run_ingestion")

    logger.info("Starting Swing Scanner Data Ingestion Engine v0.1.0")

    pipeline = IngestionPipeline(
        config=config,
        equity_tickers=args.tickers,  # None → uses default watchlist
    )

    result = pipeline.run()

    # ── Print summary to stdout ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  INGESTION COMPLETE")
    print("=" * 60)
    print(result.summary())
    print(f"\nDate range : {result.date_range_start} → {result.date_range_end}")
    print(f"Symbols OK : {', '.join(result.symbols_fetched[:5])}{'…' if len(result.symbols_fetched) > 5 else ''}")
    if result.symbols_failed:
        print(f"Failed     : {', '.join(result.symbols_failed)}")
    if result.warnings:
        print(f"\nWarnings ({len(result.warnings)}):")
        for w in result.warnings:
            print(f"  ⚠  {w}")

    print("\nUnified DataFrame sample:")
    df = result.unified_df
    if not df.empty:
        # Show a compact view: dates × close columns only
        close_cols = [c for c in df.columns if c.endswith("_close")][:8]
        print(df[close_cols].tail(5).to_string())

    print("=" * 60 + "\n")

    # ── Optional save ─────────────────────────────────────────────────────────
    if args.save and not df.empty:
        out_path = config.data_dir / "unified_ohlcv.parquet"
        df.to_parquet(out_path)
        logger.info("Saved unified DataFrame → %s", out_path)
        print(f"Saved to: {out_path}")


if __name__ == "__main__":
    main()