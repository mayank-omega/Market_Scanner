"""
swing_scanner/orchestrator/orchestrator.py
==========================================
SystemOrchestrator — the single entry-point that wires together
every previously built layer in strict pipeline order:

    Layer 2  →  Data Engine      (IngestionPipeline)
    Layer 3  →  Feature Engine   (FeatureBuilder via DataPipeline)
    Layer 4  →  ML Engine        (ModelRegistry  + PredictionService)
    Layer 4b →  Confidence/Risk  (computed inside PredictionService)
    Layer 5  →  Storage/Eval     (PerformanceService cache write)
    Layer 6  →  Structured output (OrchestratorResult)

Design rules:
  - Zero duplicate logic.  Every computation lives in its own layer.
  - Only *calls* previously built modules — never reimplements them.
  - Clean dependency injection via constructor.
  - Accepts a plain stock symbol string; returns a plain dict.
  - Production-ready: structured logging, timing, graceful error path.

Usage::

    from swing_scanner.config.settings import AppConfig, app_config
    from swing_scanner.orchestrator import SystemOrchestrator

    orch = SystemOrchestrator.build(app_config)
    result = orch.run("RELIANCE")
    print(result.to_dict())
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from swing_scanner.api.services.data_pipeline import DataPipeline
from swing_scanner.api.services.model_registry import ModelRegistry
from swing_scanner.api.services.performance_service import PerformanceService
from swing_scanner.api.services.prediction_service import PredictionService
from swing_scanner.config.settings import AppConfig
from swing_scanner.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Output contract
# ---------------------------------------------------------------------------

@dataclass
class OrchestratorResult:
    """
    Structured output returned by SystemOrchestrator.run().

    Mirrors the required output schema exactly while also carrying
    richer metadata for logging and downstream storage.
    """
    # ── Core prediction fields ────────────────────────────────────────────
    stock:               str
    bullish_probability: float
    bearish_probability: float
    confidence:          str          # "High" | "Medium" | "Low"
    confidence_score:    float        # 0.0 → 1.0
    risk_score:          int          # 1 → 5
    direction:           str          # "BULLISH" | "BEARISH" | "NEUTRAL"
    expected_move_pct:   float
    hold_days:           int

    # ── Price targets ─────────────────────────────────────────────────────
    current_price:   Optional[float] = None
    target_price:    Optional[float] = None
    stop_loss_price: Optional[float] = None

    # ── Human-readable explanation ────────────────────────────────────────
    explanation:     str = ""

    # ── Metadata ──────────────────────────────────────────────────────────
    timestamp:       datetime = field(default_factory=datetime.utcnow)
    model_version:   str = "unknown"
    as_of_date:      str = ""
    pipeline_ms:     float = 0.0    # total wall-clock time in ms
    success:         bool = True
    error:           Optional[str] = None

    # ── Rich snapshots (for API / dashboard consumption) ──────────────────
    technicals:      Dict[str, Any] = field(default_factory=dict)
    macro:           Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Return the canonical output dictionary.

        Keys match the required contract::

            {
                stock, bullish_probability, bearish_probability,
                confidence, risk_score, explanation, timestamp
            }

        Plus extended fields for richer consumers.
        """
        return {
            # ── Required contract ────────────────────────────────────────
            "stock":               self.stock,
            "bullish_probability": self.bullish_probability,
            "bearish_probability": self.bearish_probability,
            "confidence":          self.confidence,
            "risk_score":          self.risk_score,
            "explanation":         self.explanation,
            "timestamp":           self.timestamp.isoformat(),
            # ── Extended fields ──────────────────────────────────────────
            "direction":           self.direction,
            "confidence_score":    self.confidence_score,
            "expected_move_pct":   self.expected_move_pct,
            "hold_days":           self.hold_days,
            "current_price":       self.current_price,
            "target_price":        self.target_price,
            "stop_loss_price":     self.stop_loss_price,
            "model_version":       self.model_version,
            "as_of_date":          self.as_of_date,
            "pipeline_ms":         round(self.pipeline_ms, 1),
            "success":             self.success,
            "error":               self.error,
            "technicals":          self.technicals,
            "macro":               self.macro,
        }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class SystemOrchestrator:
    """
    Connects all previously built layers into one unified pipeline.

    Parameters
    ----------
    data_pipeline : DataPipeline
        Layer 2+3 — fetches market data and runs feature engineering.
        Uses a 30-minute in-memory cache to avoid redundant yfinance calls.

    model_registry : ModelRegistry
        Layer 4 — serves pre-trained per-symbol sklearn/lightgbm models
        loaded from  {model_dir}/<SYMBOL>.pkl.

    prediction_service : PredictionService
        Layer 4 — runs inference + builds confidence/risk scores.
        Delegates all computation to the pre-built service.

    performance_service : PerformanceService
        Layer 5 — reads/writes the backtested performance cache.
        Called after each prediction to trigger a cache refresh
        so the /performance endpoint always reflects recent trades.

    config : AppConfig
        Application-wide settings injected throughout.

    Notes
    -----
    Use the class-method ``SystemOrchestrator.build(config)`` to
    construct a fully wired instance in one call.
    """

    def __init__(
        self,
        data_pipeline:      DataPipeline,
        model_registry:     ModelRegistry,
        prediction_service: PredictionService,
        performance_service: PerformanceService,
        config:             AppConfig,
    ) -> None:
        self._pipeline     = data_pipeline
        self._registry     = model_registry
        self._predictor    = prediction_service
        self._performance  = performance_service
        self._cfg          = config
        logger.info(
            "SystemOrchestrator initialised | models_loaded=%d",
            len(model_registry.list_symbols()),
        )

    # ── Factory ───────────────────────────────────────────────────────────

    @classmethod
    def build(cls, config: AppConfig) -> "SystemOrchestrator":
        """
        Convenience factory — wires all layers from a single AppConfig.

        Use this when calling the orchestrator standalone (e.g. in scripts
        or tests).  The FastAPI app uses the existing DI singletons instead.

        Parameters
        ----------
        config : AppConfig
            Application configuration (model_dir, symbol universe, etc.)
        """
        from swing_scanner.api.config import APISettings

        api_settings = APISettings()

        # Layer 4: model registry
        registry = ModelRegistry(model_dir=Path(api_settings.model_dir))
        registry.load_all()

        # Layer 2+3: data + feature pipeline
        pipeline = DataPipeline(config=config)

        # Layer 4: prediction + confidence/risk
        predictor = PredictionService(
            registry=registry,
            pipeline=pipeline,
            config=config,
        )

        # Layer 5: performance / evaluation cache
        perf_service = PerformanceService(settings=api_settings)

        return cls(
            data_pipeline=pipeline,
            model_registry=registry,
            prediction_service=predictor,
            performance_service=perf_service,
            config=config,
        )

    # ── Main entry-point ──────────────────────────────────────────────────

    def run(self, symbol: str, force_refresh: bool = False) -> OrchestratorResult:
        """
        Execute the full pipeline for a single stock symbol.

        Pipeline stages
        ---------------
        1. Normalise symbol (e.g. ``RELIANCE`` → ``RELIANCE.NS``)
        2. Fetch market data + generate features  (Layer 2 → 3)
        3. Run ML model inference                 (Layer 4)
        4. Compute confidence + risk              (Layer 4 — PredictionService)
        5. Refresh performance cache              (Layer 5)
        6. Build and return OrchestratorResult    (Layer 6)

        Parameters
        ----------
        symbol : str
            NSE ticker, with or without ``.NS`` suffix.
        force_refresh : bool
            Force the data pipeline to re-fetch live data,
            bypassing its 30-minute cache.

        Returns
        -------
        OrchestratorResult
            Structured result dict available via ``.to_dict()``.
            ``success=False`` on failure (never raises).
        """
        canonical = self._normalise(symbol)
        t0 = time.perf_counter()

        logger.info("Orchestrator.run START | symbol=%s", canonical)

        try:
            # ── Stage 1: Warm the data pipeline cache ─────────────────────
            # DataPipeline.get_feature_df() wraps Layer 2 (IngestionPipeline)
            # and Layer 3 (FeatureBuilder) with a 30-min TTL cache.
            # PredictionService will call it again internally; this pre-warm
            # ensures the cache is populated before timing starts.
            logger.debug("Stage 1/5 — warming data pipeline cache (force=%s)", force_refresh)
            self._pipeline.get_feature_df(force_refresh=force_refresh)

            # ── Stage 2–4: Inference + confidence + risk ──────────────────
            # PredictionService.predict() handles:
            #   • Feature row extraction for the symbol          (Layer 3)
            #   • Model lookup and predict_proba()               (Layer 4)
            #   • Confidence level + confidence score derivation (Layer 4b)
            #   • Risk score (1–5)                               (Layer 4b)
            #   • Price targets, direction, expected move        (Layer 4b)
            logger.debug("Stage 2-4/5 — running prediction for %s", canonical)
            pred = self._predictor.predict(canonical)

            # ── Stage 5: Trigger performance cache refresh ────────────────
            # PerformanceService reads the backtested JSON written by Layer 5.
            # Calling get_performance() here keeps the in-memory cache fresh
            # so /performance always reflects the latest backtest results.
            logger.debug("Stage 5/5 — refreshing performance cache")
            try:
                self._performance.get_performance()
            except Exception as perf_exc:
                # Non-fatal: prediction result is still valid
                logger.warning("Performance cache refresh failed (non-fatal): %s", perf_exc)

            # ── Stage 6: Build structured output ─────────────────────────
            elapsed_ms = (time.perf_counter() - t0) * 1000
            result = self._build_result(pred, elapsed_ms)

            logger.info(
                "Orchestrator.run OK | symbol=%s direction=%s conf=%s risk=%d "
                "bull=%.3f bear=%.3f elapsed=%.0fms",
                canonical,
                result.direction,
                result.confidence,
                result.risk_score,
                result.bullish_probability,
                result.bearish_probability,
                elapsed_ms,
            )
            return result

        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.error(
                "Orchestrator.run FAILED | symbol=%s error=%s elapsed=%.0fms",
                canonical, exc, elapsed_ms,
            )
            return self._error_result(canonical, exc, elapsed_ms)

    # ── Batch helper ──────────────────────────────────────────────────────

    def run_batch(
        self,
        symbols: Optional[list[str]] = None,
        force_refresh: bool = False,
    ) -> list[OrchestratorResult]:
        """
        Run predictions for multiple symbols, sharing one data fetch.

        The first call warms the pipeline cache; subsequent symbols
        re-use the cached feature DataFrame (zero extra network calls).

        Parameters
        ----------
        symbols : list[str] | None
            Symbols to scan.  Defaults to the full NSE universe from config.
        force_refresh : bool
            Force a fresh data fetch before the batch starts.
        """
        universe = symbols or list(self._cfg.symbols.NSE_EQUITIES)
        logger.info("Orchestrator.run_batch START | n=%d", len(universe))

        # Warm cache once for the whole batch
        try:
            self._pipeline.get_feature_df(force_refresh=force_refresh)
        except Exception as exc:
            logger.error("Batch cache warm failed: %s", exc)

        results = []
        for sym in universe:
            results.append(self.run(sym, force_refresh=False))

        ok    = sum(1 for r in results if r.success)
        bulls = sum(1 for r in results if r.direction == "BULLISH" and r.success)
        logger.info(
            "Orchestrator.run_batch DONE | ok=%d/%d bullish=%d",
            ok, len(results), bulls,
        )
        return results

    # ── Private helpers ───────────────────────────────────────────────────

    def _normalise(self, symbol: str) -> str:
        """Ensure symbol has .NS suffix for NSE stocks."""
        s = symbol.upper().strip()
        return s if "." in s else f"{s}.NS"

    def _build_result(self, pred, elapsed_ms: float) -> OrchestratorResult:
        """
        Convert PredictionResponse (Layer 4 schema) → OrchestratorResult.

        Does not recompute anything — only maps field names.
        """
        bull = pred.bullish_probability
        bear = round(1.0 - bull, 4)

        return OrchestratorResult(
            stock               = pred.symbol,
            bullish_probability = bull,
            bearish_probability = bear,
            confidence          = pred.confidence_level.value
                                  if hasattr(pred.confidence_level, "value")
                                  else str(pred.confidence_level),
            confidence_score    = pred.confidence_score,
            risk_score          = pred.risk_score,
            direction           = pred.direction.value
                                  if hasattr(pred.direction, "value")
                                  else str(pred.direction),
            expected_move_pct   = pred.expected_move_pct,
            hold_days           = pred.hold_days,
            current_price       = pred.current_price,
            target_price        = pred.target_price,
            stop_loss_price     = pred.stop_loss_price,
            explanation         = self._build_explanation(pred),
            timestamp           = pred.generated_at,
            model_version       = pred.model_version,
            as_of_date          = str(pred.as_of_date),
            pipeline_ms         = elapsed_ms,
            success             = True,
            error               = None,
            technicals          = pred.technicals.model_dump()
                                  if hasattr(pred.technicals, "model_dump")
                                  else dict(pred.technicals),
            macro               = pred.macro.model_dump()
                                  if hasattr(pred.macro, "model_dump")
                                  else dict(pred.macro),
        )

    def _build_explanation(self, pred) -> str:
        """
        Compose a one-sentence human-readable explanation.
        Uses only data already present in PredictionResponse — no new logic.
        """
        sym    = pred.symbol.replace(".NS", "")
        dir_   = pred.direction.value if hasattr(pred.direction, "value") else str(pred.direction)
        conf   = pred.confidence_level.value if hasattr(pred.confidence_level, "value") else str(pred.confidence_level)
        bull   = pred.bullish_probability
        risk   = pred.risk_score
        move   = pred.expected_move_pct
        sign   = "+" if move >= 0 else ""
        rsi    = getattr(pred.technicals, "rsi_14", None)
        rsi_s  = f", RSI {rsi:.1f}" if rsi is not None else ""

        direction_words = {
            "BULLISH": "bullish setup",
            "BEARISH": "bearish setup",
            "NEUTRAL": "neutral/sideways setup",
        }
        setup = direction_words.get(dir_, "signal")

        return (
            f"{sym} shows a {conf.lower()}-confidence {setup} "
            f"({bull:.0%} bullish probability{rsi_s}), "
            f"with an expected move of {sign}{move:.1f}% "
            f"over {pred.hold_days} trading days "
            f"and a risk score of {risk}/5."
        )

    def _error_result(
        self, symbol: str, exc: Exception, elapsed_ms: float
    ) -> OrchestratorResult:
        """Return a safe neutral result on pipeline failure."""
        return OrchestratorResult(
            stock               = symbol,
            bullish_probability = 0.5,
            bearish_probability = 0.5,
            confidence          = "Low",
            confidence_score    = 0.0,
            risk_score          = 5,
            direction           = "NEUTRAL",
            expected_move_pct   = 0.0,
            hold_days           = 0,
            explanation         = f"Pipeline error for {symbol}: {exc}",
            timestamp           = datetime.utcnow(),
            pipeline_ms         = elapsed_ms,
            success             = False,
            error               = str(exc),
        )
