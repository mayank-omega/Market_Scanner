"""verify_layer4.py – Quick smoke test for Layer 4 (ML Prediction).

Run from the project root:
    python verify_layer4.py

This script does NOT require real NSE data.  It generates synthetic features
that match the Layer 3 contract, trains a model, and runs a prediction so you
can confirm the entire pipeline is wired correctly before wiring into the API.
"""
from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("verify_layer4")


def _synthetic_df(symbol: str = "reliance", n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2021-01-01", periods=n, freq="B")
    close = 2000.0 * np.cumprod(1 + rng.normal(0.001, 0.015, n))
    return pd.DataFrame(
        {
            f"{symbol}_close": close,
            f"{symbol}_rsi_14": rng.uniform(20, 80, n),
            f"{symbol}_macd_12_26": rng.normal(0, 5, n),
            f"{symbol}_atr_14": rng.uniform(10, 50, n),
            f"{symbol}_momentum_3d": rng.normal(0, 0.02, n),
            f"{symbol}_momentum_5d": rng.normal(0, 0.03, n),
            f"{symbol}_volume_spike_20": rng.uniform(0.5, 2.0, n),
            f"{symbol}_trend_strength": rng.uniform(0, 1, n),
            f"{symbol}_volatility_score": rng.uniform(0, 1, n),
            "sp500_daily_return": rng.normal(0, 0.01, n),
            "crude_oil_daily_return": rng.normal(0, 0.015, n),
            "usdinr_daily_return": rng.normal(0, 0.005, n),
            "india_vix_zscore": rng.normal(0, 1, n),
            "global_market_bias": rng.uniform(-1, 1, n),
        },
        index=idx,
    )


def main() -> int:
    logger.info("=" * 60)
    logger.info("Layer 4 – ML Prediction  Smoke Test")
    logger.info("=" * 60)

    # ── 1. Import layer ────────────────────────────────────────────────────
    try:
        from swing_scanner.config.ml_settings import MLConfig
        from swing_scanner.services.ml import ModelPredictor, ModelTrainer
    except ImportError as exc:
        logger.error("Import failed – ensure the package is installed: %s", exc)
        return 1

    logger.info("[✓] Imports OK")

    # ── 2. Build synthetic feature DataFrame ───────────────────────────────
    symbols = ["reliance", "tcs", "infy"]
    dfs = [_synthetic_df(s) for s in symbols]
    feature_df = pd.concat(dfs, axis=1)
    logger.info("[✓] Synthetic feature_df  shape=%s", feature_df.shape)

    # ── 3. Train ───────────────────────────────────────────────────────────
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = MLConfig()
        cfg.model_dir = Path(tmpdir) / "models"
        cfg.n_splits = 3
        cfg.min_rows_for_training = 60

        trainer = ModelTrainer(cfg)
        results = trainer.train_all(feature_df, symbols)

        if len(results) != len(symbols):
            logger.error("Expected %d results, got %d", len(symbols), len(results))
            return 1

        for sym, res in results.items():
            logger.info(
                "[✓] Trained %s  version=%s  accuracy=%.4f  roc_auc=%.4f",
                sym,
                res.model_version,
                res.metrics.accuracy,
                res.metrics.roc_auc,
            )
            logger.info(
                "    Top-3 features: %s",
                list(res.feature_importance.top_n(3).keys()),
            )

        # ── 4. Predict ─────────────────────────────────────────────────────
        predictor = ModelPredictor(cfg)
        batch = predictor.predict_all(feature_df, symbols)

        if len(batch.predictions) != len(symbols):
            logger.error(
                "Expected %d predictions, got %d",
                len(symbols),
                len(batch.predictions),
            )
            return 1

        for pred in batch.predictions:
            logger.info(
                "[✓] %s → %s  bull=%.2f%%  bear=%.2f%%  confidence=%.2f%%",
                pred.symbol.upper(),
                pred.predicted_direction,
                pred.bullish_probability * 100,
                pred.bearish_probability * 100,
                pred.confidence * 100,
            )

        logger.info("")
        logger.info("Top Bullish picks:")
        for p in batch.top_bullish(3):
            logger.info("  %s  %.2f%%", p.symbol.upper(), p.bullish_probability * 100)

        logger.info("Top Bearish picks:")
        for p in batch.top_bearish(3):
            logger.info("  %s  %.2f%%", p.symbol.upper(), p.bearish_probability * 100)

        logger.info("")
        logger.info("=" * 60)
        logger.info("Layer 4 smoke test PASSED ✓")
        logger.info("=" * 60)
        return 0


if __name__ == "__main__":
    sys.exit(main())
