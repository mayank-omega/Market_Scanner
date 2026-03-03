"""
verify_scoring.py
=================
End-to-end smoke test for the Confidence & Risk Scoring Engine.

Runs standalone — no real NSE data required.
Also demonstrates integration with Layer 4 output via signal_builder.

Run:
    python verify_scoring.py
"""

from __future__ import annotations

import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("verify_scoring")


def main() -> int:
    logger.info("=" * 65)
    logger.info("Confidence & Risk Scoring Engine — Smoke Test")
    logger.info("=" * 65)

    # ── 1. Imports ─────────────────────────────────────────────────────────
    try:
        from swing_scanner.services.scoring import (
            ConfidenceEngine, SignalInput, ConfidenceLevel, SignalDirection,
        )
        from swing_scanner.config.scoring_config import ScoringConfig
    except ImportError as exc:
        logger.error("Import failed: %s", exc)
        return 1
    logger.info("[✓] Imports OK")

    engine = ConfidenceEngine()

    # ── 2. Named scenarios ─────────────────────────────────────────────────
    scenarios = [
        dict(
            label            = "Ideal Bullish",
            symbol           = "RELIANCE",
            bullish_prob     = 0.82,
            bearish_prob     = 0.18,
            volatility_score = 0.15,
            trend_strength   = 0.78,
            global_bias      = 0.45,
        ),
        dict(
            label            = "Strong Bearish",
            symbol           = "TCS",
            bullish_prob     = 0.22,
            bearish_prob     = 0.78,
            volatility_score = 0.25,
            trend_strength   = 0.65,
            global_bias      = -0.50,
        ),
        dict(
            label            = "High Volatility + Weak Edge",
            symbol           = "INFY",
            bullish_prob     = 0.55,
            bearish_prob     = 0.45,
            volatility_score = 0.88,
            trend_strength   = 0.20,
            global_bias      = -0.30,
        ),
        dict(
            label            = "Contrary Macro",
            symbol           = "HDFCBANK",
            bullish_prob     = 0.68,
            bearish_prob     = 0.32,
            volatility_score = 0.45,
            trend_strength   = 0.55,
            global_bias      = -0.60,
        ),
        dict(
            label            = "Near-Neutral Edge",
            symbol           = "WIPRO",
            bullish_prob     = 0.52,
            bearish_prob     = 0.48,
            volatility_score = 0.40,
            trend_strength   = 0.35,
            global_bias      = 0.08,
        ),
        dict(
            label            = "Compound Divergence",
            symbol           = "SBIN",
            bullish_prob     = 0.54,
            bearish_prob     = 0.46,
            volatility_score = 0.72,
            trend_strength   = 0.25,
            global_bias      = 0.05,
        ),
    ]

    logger.info("")
    logger.info("%-25s %-10s %-9s %-10s %s",
                "Scenario", "Direction", "Conf", "Risk", "Summary")
    logger.info("-" * 90)

    for sc in scenarios:
        label = sc.pop("label")
        signal = SignalInput(**sc)
        result = engine.score(signal)

        logger.info(
            "%-25s %-10s %-9s %2d/10      %s",
            label,
            result.direction.value,
            result.confidence_level.value,
            result.risk_score,
            result.explanation[:80] + "…",
        )

    # ── 3. Full explanation for one signal ─────────────────────────────────
    logger.info("")
    logger.info("── Full explanation (Ideal Bullish) ──────────────────────────────────")
    signal = SignalInput(
        symbol="RELIANCE", bullish_prob=0.82, bearish_prob=0.18,
        volatility_score=0.15, trend_strength=0.78, global_bias=0.45,
    )
    result = engine.score(signal)
    logger.info(result.explanation)

    logger.info("")
    logger.info("── Dimension breakdown ───────────────────────────────────────────────")
    for dim in result.dimension_scores:
        logger.info("  [%-28s]  delta=%+.2f  %s",
                    dim.name, dim.risk_delta, dim.clauses[0][:60])

    # ── 4. Config override demo ────────────────────────────────────────────
    logger.info("")
    logger.info("── Custom config (conservative — higher base risk) ───────────────────")
    conservative = ConfidenceEngine(config=ScoringConfig(base_risk=7.0))
    r = conservative.score(signal)
    logger.info("Same signal with base_risk=7.0 → risk=%d/10  conf=%s",
                r.risk_score, r.confidence_level.value)

    # ── 5. Batch scoring ───────────────────────────────────────────────────
    logger.info("")
    logger.info("── Batch scoring (3 signals) ─────────────────────────────────────────")
    batch_signals = [
        SignalInput("BAJFINANCE", 0.74, 0.26, 0.30, 0.70, 0.35),
        SignalInput("MARUTI",     0.38, 0.62, 0.55, 0.45, -0.20),
        SignalInput("NTPC",       0.51, 0.49, 0.40, 0.50, 0.12),
    ]
    batch_results = engine.score_batch(batch_signals)
    for r in batch_results:
        logger.info("  %s → %s | conf=%s | risk=%d/10",
                    r.symbol, r.direction.value,
                    r.confidence_level.value, r.risk_score)

    logger.info("")
    logger.info("=" * 65)
    logger.info("Scoring Engine smoke test PASSED ✓")
    logger.info("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(main())
