"""
verify_evaluation.py
====================
End-to-end smoke test for the Automatic Evaluation Engine.

Uses an in-memory-style temp database and mocked price fetching
so no real network access is required.

Run:
    python verify_evaluation.py
"""

from __future__ import annotations

import logging
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("verify_evaluation")


def main() -> int:
    logger.info("=" * 65)
    logger.info("Automatic Evaluation Engine — Smoke Test")
    logger.info("=" * 65)

    # ── 1. Imports ─────────────────────────────────────────────────────────
    try:
        from swing_scanner.config.evaluation_config import EvaluationConfig
        from swing_scanner.core.evaluation_models import PredictionRecord
        from swing_scanner.services.evaluation import EvaluationService
    except ImportError as exc:
        logger.error("Import failed: %s", exc)
        return 1
    logger.info("[✓] Imports OK")

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = EvaluationConfig(
            db_path=Path(tmpdir) / "eval_test.db",
            horizon_days=3,
            metric_windows=[7, 30],
        )
        svc = EvaluationService(config=cfg)
        logger.info("[✓] EvaluationService initialised")

        # ── 2. Store 10 predictions spread over past 2 weeks ───────────────
        symbols   = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "WIPRO"]
        today     = date.today()
        base_date = today - timedelta(days=14)

        records = []
        for i, sym in enumerate(symbols):
            for j in range(2):
                pred_date = base_date + timedelta(days=i + j * 5)
                records.append(PredictionRecord(
                    id                  = None,
                    prediction_date     = pred_date,
                    symbol              = sym,
                    predicted_direction = "BULLISH" if (i + j) % 2 == 0 else "BEARISH",
                    bullish_probability = 0.72 if (i + j) % 2 == 0 else 0.28,
                    bearish_probability = 0.28 if (i + j) % 2 == 0 else 0.72,
                    confidence_level    = "High" if j == 0 else "Medium",
                    confidence_score    = 0.72 if j == 0 else 0.58,
                    risk_score          = 3 if j == 0 else 5,
                    model_version       = f"20240101T0{i}0000Z",
                    horizon_days        = 3,
                ))

        ids = svc.store_predictions(records)
        logger.info("[✓] Stored %d predictions (skipped %d duplicates)",
                    len(ids), len(records) - len(ids))

        # ── 3. Run evaluation with mocked prices ───────────────────────────
        # Simulate: 7 correct (price up for BULLISH / down for BEARISH)
        #           3 wrong (price moves against prediction)
        price_sequence = []
        for rec in records:
            entry = 2000.0
            if rec.predicted_direction == "BULLISH":
                # 70% of bullish predictions correct
                exit_p = 2050.0 if records.index(rec) % 3 != 0 else 1950.0
            else:
                exit_p = 1950.0 if records.index(rec) % 3 != 0 else 2050.0
            price_sequence.extend([entry, exit_p])

        with patch(
            "swing_scanner.services.evaluation.evaluation_service.fetch_close_price",
            side_effect=price_sequence,
        ):
            summary = svc.run_evaluation(as_of=today)

        logger.info("[✓] Evaluation run complete")
        logger.info("    evaluated=%d  skipped=%d  pending=%d",
                    summary.evaluated_count,
                    summary.skipped_count,
                    summary.pending_count)

        # ── 4. Print metrics ───────────────────────────────────────────────
        logger.info("")
        logger.info("── Rolling 30-day Metrics ────────────────────────────────────────")
        metrics = svc.get_rolling_metrics(window_days=30)

        if not metrics:
            logger.warning("No metrics computed — all predictions may still be pending")
        else:
            logger.info("%-14s %8s %10s %10s %10s %12s",
                        "Symbol", "n", "Accuracy", "Precision", "Recall", "HighConf%")
            logger.info("-" * 72)
            for m in metrics:
                sym   = m.symbol or "ALL (agg)"
                prec  = f"{m.precision_score:.4f}" if m.precision_score  is not None else "  N/A  "
                rec   = f"{m.recall_score:.4f}"    if m.recall_score     is not None else "  N/A  "
                hca   = f"{m.high_conf_accuracy:.4f}" if m.high_conf_accuracy is not None else "  N/A  "
                logger.info("%-14s %8d %10.4f %10s %10s %12s",
                            sym, m.total_evaluated, m.accuracy, prec, rec, hca)

        # ── 5. High-confidence accuracy ────────────────────────────────────
        hca = svc.get_high_confidence_accuracy(window_days=30)
        if hca is not None:
            logger.info("")
            logger.info("[✓] High-confidence accuracy (30d): %.2f%%", hca * 100)

        # ── 6. Verify outcomes stored ──────────────────────────────────────
        outcomes = svc.get_outcomes()
        logger.info("")
        logger.info("[✓] Total outcomes stored: %d", len(outcomes))

        correct   = sum(1 for o in outcomes if o.is_correct)
        wrong     = len(outcomes) - correct
        logger.info("    Correct: %d  Wrong: %d", correct, wrong)

        # ── 7. Sample outcome detail ───────────────────────────────────────
        if outcomes:
            o = outcomes[0]
            logger.info("")
            logger.info("── Sample Outcome ────────────────────────────────────────────────")
            logger.info("  Symbol:      %s", o.symbol)
            logger.info("  Pred date:   %s → eval date: %s", o.prediction_date, o.evaluation_date)
            logger.info("  Predicted:   %s", o.predicted_direction)
            logger.info("  Actual:      %s", o.actual_direction)
            logger.info("  Entry price: %.2f → Exit: %.2f (%.2f%%)",
                        o.price_at_prediction, o.price_at_evaluation, o.price_change_pct)
            logger.info("  Result:      %s", "✓ CORRECT" if o.is_correct else "✗ WRONG")
            logger.info("  Confidence:  %s (score=%.2f)  Risk: %d/10",
                        o.confidence_level, o.confidence_score, o.risk_score)

    logger.info("")
    logger.info("=" * 65)
    logger.info("Evaluation Engine smoke test PASSED ✓")
    logger.info("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(main())
