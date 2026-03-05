"""
health_check.py
===============
System health check — instantiates every major class, verifies
methods exist, checks model files, and tests the database connection.

Called by:  python main.py health
Standalone: python health_check.py

Returns exit code 0 on full pass, 1 if any check fails.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Callable

logger = logging.getLogger("health_check")

# ── Result tracking ───────────────────────────────────────────────────────
_results: list[tuple[str, bool, str]] = []   # (name, passed, detail)


def _check(name: str, fn: Callable[[], str]) -> bool:
    """Run one check. Logs result. Returns True on pass."""
    try:
        detail = fn()
        logger.info("  ✓  %-45s  %s", name, detail or "")
        _results.append((name, True, detail or ""))
        return True
    except Exception as exc:
        logger.error("  ✗  %-45s  %s", name, exc)
        _results.append((name, False, str(exc)))
        return False


# ─────────────────────────────────────────────────────────────────────────
# Check groups
# ─────────────────────────────────────────────────────────────────────────

def check_config() -> None:
    logger.info("── Config ──────────────────────────────────────────────")

    def _app_config():
        from swing_scanner.config.settings import app_config
        syms = list(app_config.symbols.NSE_EQUITIES)
        assert len(syms) > 0, "NSE_EQUITIES is empty"
        return f"{len(syms)} symbols configured"

    def _api_settings():
        from swing_scanner.api.config import APISettings
        s = APISettings()
        assert hasattr(s, "model_dir"),             "model_dir missing"
        assert hasattr(s, "performance_cache_path"), "performance_cache_path missing"
        return f"model_dir={s.model_dir}"

    _check("AppConfig loads + NSE_EQUITIES populated",      _app_config)
    _check("APISettings loads + required fields present",   _api_settings)


def check_ingestion() -> None:
    logger.info("── Ingestion (Layer 2) ─────────────────────────────────")

    def _pipeline_class():
        from swing_scanner.services.ingestion.pipeline import IngestionPipeline
        assert hasattr(IngestionPipeline, "run"),                   "run() missing"
        assert hasattr(IngestionPipeline, "get_unified_dataframe"), "get_unified_dataframe() missing"
        return "IngestionPipeline methods verified"

    def _sub_services():
        from swing_scanner.services.ingestion.equity_fetcher  import EquityFetcher
        from swing_scanner.services.ingestion.context_fetcher import ContextFetcher
        from swing_scanner.services.ingestion.data_cleaner    import DataCleaner
        from swing_scanner.services.ingestion.data_merger     import DataMerger
        return "EquityFetcher, ContextFetcher, DataCleaner, DataMerger imported"

    def _parquet_exists():
        p = Path("swing_scanner/data/unified_ohlcv.parquet")
        if p.exists():
            mb = p.stat().st_size / 1_048_576
            return f"found ({mb:.1f} MB)"
        return "not yet generated (run: python main.py ingest)"

    _check("IngestionPipeline class + methods",     _pipeline_class)
    _check("Ingestion sub-services importable",     _sub_services)
    _check("unified_ohlcv.parquet cache",           _parquet_exists)


def check_features() -> None:
    logger.info("── Features (Layer 3) ──────────────────────────────────")

    def _feature_builder():
        from swing_scanner.services.features.feature_builder import FeatureBuilder
        assert hasattr(FeatureBuilder, "build"), "build() missing"
        return "FeatureBuilder.build() verified"

    def _indicators():
        from swing_scanner.services.features.technical_indicators import rsi, macd, atr
        from swing_scanner.services.features.macro_features import daily_return, vix_zscore
        return "rsi, macd, atr, daily_return, vix_zscore importable"

    def _data_pipeline():
        from swing_scanner.config.settings import app_config
        from swing_scanner.api.services.data_pipeline import DataPipeline
        dp = DataPipeline(config=app_config)
        assert hasattr(dp, "get_feature_df"),   "get_feature_df() missing"
        assert hasattr(dp, "invalidate_cache"), "invalidate_cache() missing"
        return "DataPipeline methods verified (cache not warmed)"

    _check("FeatureBuilder class + build()",        _feature_builder)
    _check("Technical + macro indicator functions", _indicators)
    _check("DataPipeline (API wrapper) methods",    _data_pipeline)


def check_ml() -> None:
    logger.info("── ML Engine (Layer 4) ─────────────────────────────────")

    def _trainer():
        from swing_scanner.services.ml.trainer import ModelTrainer
        assert hasattr(ModelTrainer, "train_all"), "train_all() missing"
        return "ModelTrainer.train_all() verified"

    def _predictor():
        # FIX: class is ModelPredictor, not Predictor
        from swing_scanner.services.ml.predictor import ModelPredictor
        assert hasattr(ModelPredictor, "predict"), "predict() missing"
        return "ModelPredictor.predict() verified"

    def _model_registry():
        from swing_scanner.api.config import APISettings
        from swing_scanner.api.services.model_registry import ModelRegistry
        settings = APISettings()
        registry = ModelRegistry(model_dir=Path(settings.model_dir))
        registry.load_all()
        symbols = registry.list_symbols()
        if symbols:
            return f"models loaded: {', '.join(symbols)}"
        return "no trained models found (run: python main.py train)"

    def _model_files():
        from swing_scanner.api.config import APISettings
        model_dir = Path(APISettings().model_dir)
        if not model_dir.exists():
            return "model_dir does not exist yet — train first"
        # FIX: models are stored in per-symbol subdirectories as .pkl files
        pkls = list(model_dir.rglob("*.pkl"))
        if pkls:
            stems = [p.parent.name for p in pkls]
            return f"{len(pkls)} .pkl files: {stems}"
        return "no .pkl files found — train first"

    def _prediction_service():
        from swing_scanner.api.services.prediction_service import PredictionService
        assert hasattr(PredictionService, "predict"), "predict() missing"
        return "PredictionService.predict() verified"

    _check("ModelTrainer class + train_all()",      _trainer)
    _check("ModelPredictor class + predict()",      _predictor)
    _check("ModelRegistry loads .pkl files",        _model_registry)
    _check("Model .pkl files on disk",              _model_files)
    _check("PredictionService class + predict()",   _prediction_service)


def check_scoring() -> None:
    logger.info("── Scoring / Confidence (Layer 4b) ─────────────────────")

    def _confidence_engine():
        from swing_scanner.services.scoring.confidence_engine import ConfidenceEngine
        assert hasattr(ConfidenceEngine, "score"), "score() missing"
        return "ConfidenceEngine.score() verified"

    def _signal_builder():
        # FIX: no SignalBuilder class — check the module imports cleanly
        import swing_scanner.services.scoring.signal_builder as _sb
        assert _sb is not None, "signal_builder module failed to import"
        return "signal_builder module importable"

    _check("ConfidenceEngine class + score()",  _confidence_engine)
    _check("signal_builder module importable",  _signal_builder)


def check_backtesting() -> None:
    logger.info("── Backtesting (Layer 5a) ──────────────────────────────")

    def _backtester():
        from swing_scanner.services.backtesting.backtester import Backtester
        assert hasattr(Backtester, "run"), "run() missing"
        return "Backtester.run() verified"

    def _metrics():
        from swing_scanner.services.backtesting.metrics_calculator import MetricsCalculator
        # FIX: method is compute(), not calculate()
        assert hasattr(MetricsCalculator, "compute"), "compute() missing"
        return "MetricsCalculator.compute() verified"

    def _signal_gen():
        # FIX: no SignalGenerator class — file contains SignalRecord dataclass
        from swing_scanner.services.backtesting.signal_generator import SignalRecord
        assert hasattr(SignalRecord, "__init__"), "__init__ missing"
        return "SignalRecord dataclass verified"

    _check("Backtester class + run()",              _backtester)
    _check("MetricsCalculator class + compute()",   _metrics)
    _check("SignalRecord dataclass importable",     _signal_gen)


def check_evaluation() -> None:
    logger.info("── Evaluation / Database (Layer 5b) ────────────────────")

    def _db_manager():
        from swing_scanner.services.evaluation.database_manager import DatabaseManager
        db = DatabaseManager()
        assert hasattr(db, "save_prediction"),          "save_prediction() missing"
        # FIX: method is get_predictions_for_symbol(), not get_predictions()
        assert hasattr(db, "get_predictions_for_symbol"), "get_predictions_for_symbol() missing"
        assert hasattr(db, "get_pending_evaluations"),  "get_pending_evaluations() missing"
        assert hasattr(db, "save_outcome"),             "save_outcome() missing"
        return "DatabaseManager methods verified"

    def _db_file():
        # FIX: db lives in swing_scanner/data/, not swing_scanner/
        for candidate in [
            Path("swing_scanner/data/evaluation.db"),
            Path("data/evaluation.db"),
        ]:
            if candidate.exists():
                kb = candidate.stat().st_size / 1024
                return f"found at {candidate} ({kb:.1f} KB)"
        return "not yet created (run: python main.py evaluate)"

    def _db_connection():
        import sqlite3
        for candidate in [
            Path("swing_scanner/data/evaluation.db"),
            Path("data/evaluation.db"),
        ]:
            if candidate.exists():
                conn = sqlite3.connect(str(candidate))
                tables = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
                conn.close()
                names = [t[0] for t in tables]
                assert len(names) > 0, "database exists but has no tables"
                return f"connected OK | tables: {', '.join(names)}"
        return "skipped — db file not yet created"

    def _eval_service():
        from swing_scanner.services.evaluation.evaluation_service import EvaluationService
        # FIX: method is run_evaluation(), not run()
        assert hasattr(EvaluationService, "run_evaluation"),    "run_evaluation() missing"
        assert hasattr(EvaluationService, "store_prediction"),  "store_prediction() missing"
        assert hasattr(EvaluationService, "get_rolling_metrics"), "get_rolling_metrics() missing"
        return "EvaluationService.run_evaluation() verified"

    _check("DatabaseManager class + methods",       _db_manager)
    _check("evaluation.db file on disk",            _db_file)
    _check("SQLite connection + table check",       _db_connection)
    _check("EvaluationService class + methods",     _eval_service)


def check_orchestrator() -> None:
    logger.info("── Orchestrator (Layer 7) ──────────────────────────────")

    def _import():
        from swing_scanner.orchestrator.orchestrator import (
            SystemOrchestrator, OrchestratorResult,
        )
        assert hasattr(SystemOrchestrator, "run"),       "run() missing"
        assert hasattr(SystemOrchestrator, "run_batch"), "run_batch() missing"
        assert hasattr(SystemOrchestrator, "build"),     "build() missing"
        return "SystemOrchestrator + OrchestratorResult verified"

    def _result_contract():
        from swing_scanner.orchestrator.orchestrator import OrchestratorResult
        r = OrchestratorResult(
            stock="TEST.NS", bullish_probability=0.6,
            bearish_probability=0.4, confidence="Medium",
            confidence_score=0.2, risk_score=3,
            direction="BULLISH", expected_move_pct=1.5, hold_days=3,
        )
        d = r.to_dict()
        required = {
            "stock", "bullish_probability", "bearish_probability",
            "confidence", "risk_score", "explanation", "timestamp",
        }
        missing = required - d.keys()
        assert not missing, f"Missing keys: {missing}"
        return f"to_dict() contract verified ({len(d)} keys)"

    _check("SystemOrchestrator import + methods",       _import)
    _check("OrchestratorResult.to_dict() contract",     _result_contract)


def check_api() -> None:
    logger.info("── FastAPI Layer ────────────────────────────────────────")

    def _app_importable():
        from swing_scanner.api.app import app
        assert app is not None, "app is None"
        routes = [r.path for r in app.routes]
        return f"{len(routes)} routes registered"

    def _routers():
        from swing_scanner.api.routers import health, predict, scan, performance
        return "health, predict, scan, performance routers imported"

    def _schemas():
        from swing_scanner.api.models.schemas import (
            PredictionResponse, ScanResponse,
            PerformanceResponse, HealthResponse,
        )
        return "PredictionResponse, ScanResponse, PerformanceResponse, HealthResponse"

    _check("FastAPI app instantiates + routes registered",  _app_importable)
    _check("All routers importable",                        _routers)
    _check("All response schemas importable",               _schemas)


# ─────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────

def run_health_check() -> bool:
    # Only configure logging if not already configured (prevents double output
    # when called from main.py which sets up logging at startup)
    if not logging.root.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%H:%M:%S",
        )

    # Reset results so re-runs don't accumulate duplicates
    _results.clear()

    logger.info("═" * 60)
    logger.info("  SWING SCANNER — SYSTEM HEALTH CHECK")
    logger.info("═" * 60)

    check_config()
    check_ingestion()
    check_features()
    check_ml()
    check_scoring()
    check_backtesting()
    check_evaluation()
    check_orchestrator()
    check_api()

    # ── Summary ───────────────────────────────────────────────────────────
    passed = [r for r in _results if r[1]]
    failed = [r for r in _results if not r[1]]

    logger.info("═" * 60)
    logger.info("  RESULTS:  %d passed  |  %d failed  |  %d total",
                len(passed), len(failed), len(_results))

    if failed:
        logger.error("FAILED CHECKS:")
        for name, _, detail in failed:
            logger.error("  ✗  %s — %s", name, detail)
        logger.info("═" * 60)
        return False

    logger.info("  ✅ ALL CHECKS PASSED — system is healthy")
    logger.info("═" * 60)
    return True


if __name__ == "__main__":
    passed = run_health_check()
    sys.exit(0 if passed else 1)