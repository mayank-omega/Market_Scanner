"""
orchestrator/test_orchestrator.py
===================================
Unit tests for SystemOrchestrator.

All external dependencies are fully mocked — zero network calls,
zero model files, zero external packages required.

Run from project root:
    PYTHONPATH=. python3 swing_scanner/orchestrator/test_orchestrator.py
"""
from __future__ import annotations

import math
import sys
import types
import unittest
from datetime import date, datetime
from unittest.mock import MagicMock


# ---------------------------------------------------------------------------
# Stub EVERY external dependency before any project code is imported.
# This ensures the test runs even without pydantic, numpy, pandas, etc.
# ---------------------------------------------------------------------------

def _mod(name, **attrs):
    """Register a stub module in sys.modules."""
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules.setdefault(name, m)
    return m

# Clear any previously loaded swing_scanner modules
for key in list(sys.modules):
    if key.startswith("swing_scanner"):
        del sys.modules[key]

# ── pydantic / pydantic_settings ──────────────────────────────────────────
_BM = type("BaseModel", (), {
    "__init_subclass__": classmethod(lambda cls, **kw: None),
    "model_dump": lambda self: {},
})
_mod("pydantic",          BaseModel=_BM, Field=lambda *a, **kw: None)
_mod("pydantic_settings", BaseSettings=_BM, SettingsConfigDict=lambda **kw: None)

# ── numpy / pandas ────────────────────────────────────────────────────────
_mod("numpy")
_mod("pandas")

# ── swing_scanner root (must come BEFORE sub-packages) ───────────────────
_root = _mod("swing_scanner")
_root.__path__ = ["/home/claude/project/swing_scanner"]
_root.__package__ = "swing_scanner"

# ── swing_scanner.config ─────────────────────────────────────────────────
_cfg_mod = _mod("swing_scanner.config")
_cfg_settings = _mod("swing_scanner.config.settings",
    AppConfig=MagicMock, IngestionConfig=MagicMock,
    SymbolConfig=MagicMock, FeatureConfig=MagicMock,
    app_config=MagicMock(),
)
_root.config = _cfg_mod
_cfg_mod.settings = _cfg_settings

# ── swing_scanner.core ───────────────────────────────────────────────────
_core = _mod("swing_scanner.core")
_mod("swing_scanner.core.exceptions",
    SwingScannerError=Exception, IngestionError=Exception,
    FeatureEngineeringError=Exception,
)
_mod("swing_scanner.core.models")

# ── swing_scanner.utils ──────────────────────────────────────────────────
import logging as _logging
_mod("swing_scanner.utils")
_mod("swing_scanner.utils.logger",
    get_logger=lambda name: _logging.getLogger(name))

# ── swing_scanner.services ───────────────────────────────────────────────
_mod("swing_scanner.services")
_mod("swing_scanner.services.ingestion")
_mod("swing_scanner.services.features")

# ── swing_scanner.api.* ───────────────────────────────────────────────────
_mod("swing_scanner.api")
_mod("swing_scanner.api.config",    APISettings=MagicMock, get_api_settings=MagicMock())

_schemas = _mod("swing_scanner.api.models")
_mod("swing_scanner.api.models.schemas",
    SignalDirection=MagicMock, ConfidenceLevel=MagicMock,
    PredictionResponse=_BM, ScanEntry=_BM,
)

_svc = _mod("swing_scanner.api.services")
_dp  = _mod("swing_scanner.api.services.data_pipeline",  DataPipeline=MagicMock)
_mr  = _mod("swing_scanner.api.services.model_registry", ModelRegistry=MagicMock,
             ModelMeta=MagicMock)
_ps  = _mod("swing_scanner.api.services.prediction_service", PredictionService=MagicMock)
_pf  = _mod("swing_scanner.api.services.performance_service", PerformanceService=MagicMock)

# ── orchestrator exceptions ───────────────────────────────────────────────
_mod("swing_scanner.orchestrator.exceptions",
    OrchestratorError=Exception, PipelineStageError=Exception)

# ── Now import the real orchestrator ─────────────────────────────────────
from swing_scanner.orchestrator.orchestrator import OrchestratorResult, SystemOrchestrator  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_mock_pred(
    symbol="RELIANCE.NS", bull=0.72, conf_level="High", conf_score=0.44,
    risk=2, direction="BULLISH", move=3.2, hold=3,
    price=2456.5, target=2535.2, stop=2400.0, model_ver="v1.0",
):
    p = MagicMock()
    p.symbol              = symbol
    p.bullish_probability = bull
    p.confidence_level    = MagicMock(); p.confidence_level.value = conf_level
    p.confidence_score    = conf_score
    p.risk_score          = risk
    p.direction           = MagicMock(); p.direction.value = direction
    p.expected_move_pct   = move
    p.hold_days           = hold
    p.current_price       = price
    p.target_price        = target
    p.stop_loss_price     = stop
    p.model_version       = model_ver
    p.as_of_date          = date.today()
    p.generated_at        = datetime.utcnow()
    p.technicals          = MagicMock()
    p.technicals.model_dump.return_value = {"rsi_14": 61.2}
    p.technicals.rsi_14   = 61.2
    p.macro               = MagicMock()
    p.macro.model_dump.return_value = {"sp500_daily_return": 0.5}
    return p


def _make_orch(pred=None, pred_raises=None):
    pipeline    = MagicMock()
    registry    = MagicMock(); registry.list_symbols.return_value = ["RELIANCE"]
    predictor   = MagicMock()
    performance = MagicMock()
    config      = MagicMock()
    config.symbols.NSE_EQUITIES = ["RELIANCE", "TCS"]

    if pred_raises:
        predictor.predict.side_effect = pred_raises
    elif pred:
        predictor.predict.return_value = pred

    orch = SystemOrchestrator(
        data_pipeline       = pipeline,
        model_registry      = registry,
        prediction_service  = predictor,
        performance_service = performance,
        config              = config,
    )
    return orch, pipeline, predictor, performance


# ---------------------------------------------------------------------------
# OrchestratorResult
# ---------------------------------------------------------------------------

class TestOrchestratorResult(unittest.TestCase):

    def _make(self, **kw):
        defaults = dict(stock="RELIANCE.NS", bullish_probability=0.72,
            bearish_probability=0.28, confidence="High", confidence_score=0.44,
            risk_score=2, direction="BULLISH", expected_move_pct=3.2, hold_days=3)
        defaults.update(kw)
        return OrchestratorResult(**defaults)

    def test_to_dict_has_all_required_keys(self):
        d = self._make().to_dict()
        required = {"stock","bullish_probability","bearish_probability",
                    "confidence","risk_score","explanation","timestamp"}
        self.assertTrue(required.issubset(d.keys()),
            f"Missing keys: {required - d.keys()}")

    def test_probabilities_sum_to_one(self):
        r = self._make(bullish_probability=0.65, bearish_probability=0.35)
        self.assertAlmostEqual(r.bullish_probability + r.bearish_probability, 1.0, places=4)

    def test_timestamp_is_iso_string_in_dict(self):
        d = self._make().to_dict()
        self.assertIsInstance(d["timestamp"], str)
        datetime.fromisoformat(d["timestamp"])  # must not raise

    def test_error_result_flags(self):
        r = self._make(success=False, error="boom")
        self.assertFalse(r.success)
        self.assertEqual(r.error, "boom")
        self.assertFalse(r.to_dict()["success"])

    def test_extended_fields_present(self):
        d = self._make().to_dict()
        for key in ("direction","confidence_score","expected_move_pct",
                    "hold_days","model_version","pipeline_ms"):
            self.assertIn(key, d)


# ---------------------------------------------------------------------------
# SystemOrchestrator.run()
# ---------------------------------------------------------------------------

class TestOrchestratorRun(unittest.TestCase):

    def test_successful_run_core_fields(self):
        pred = _make_mock_pred()
        orch, _, _, _ = _make_orch(pred=pred)
        r = orch.run("RELIANCE")
        self.assertTrue(r.success)
        self.assertEqual(r.stock, "RELIANCE.NS")
        self.assertEqual(r.direction, "BULLISH")
        self.assertAlmostEqual(r.bullish_probability, 0.72)
        self.assertAlmostEqual(r.bearish_probability, 0.28, places=4)
        self.assertEqual(r.confidence, "High")
        self.assertEqual(r.risk_score, 2)

    def test_symbol_normalised_no_suffix(self):
        pred = _make_mock_pred(symbol="TCS.NS")
        orch, _, predictor, _ = _make_orch(pred=pred)
        orch.run("TCS")
        predictor.predict.assert_called_once_with("TCS.NS")

    def test_symbol_normalised_lowercase(self):
        pred = _make_mock_pred(symbol="INFY.NS")
        orch, _, predictor, _ = _make_orch(pred=pred)
        orch.run("infy")
        predictor.predict.assert_called_once_with("INFY.NS")

    def test_symbol_ns_suffix_preserved(self):
        pred = _make_mock_pred(symbol="HDFCBANK.NS")
        orch, _, predictor, _ = _make_orch(pred=pred)
        orch.run("HDFCBANK.NS")
        predictor.predict.assert_called_once_with("HDFCBANK.NS")

    def test_pipeline_called_before_prediction(self):
        call_order = []
        pred = _make_mock_pred()
        orch, pipeline, predictor, _ = _make_orch(pred=pred)
        pipeline.get_feature_df.side_effect = lambda **kw: call_order.append("pipeline")
        predictor.predict.side_effect       = lambda s: (call_order.append("predict") or pred)
        orch.run("RELIANCE")
        self.assertLess(call_order.index("pipeline"), call_order.index("predict"))

    def test_performance_cache_refreshed(self):
        pred = _make_mock_pred()
        orch, _, _, performance = _make_orch(pred=pred)
        orch.run("RELIANCE")
        performance.get_performance.assert_called_once()

    def test_explanation_contains_symbol(self):
        pred = _make_mock_pred(symbol="BAJFINANCE.NS")
        orch, _, _, _ = _make_orch(pred=pred)
        r = orch.run("BAJFINANCE")
        self.assertIn("BAJFINANCE", r.explanation)

    def test_explanation_contains_direction(self):
        pred = _make_mock_pred(direction="BEARISH")
        orch, _, _, _ = _make_orch(pred=pred)
        r = orch.run("RELIANCE")
        self.assertIn("bearish", r.explanation.lower())

    def test_explanation_contains_probability(self):
        pred = _make_mock_pred(bull=0.72)
        orch, _, _, _ = _make_orch(pred=pred)
        r = orch.run("RELIANCE")
        self.assertIn("72%", r.explanation)

    def test_prediction_failure_returns_error_result(self):
        orch, _, _, _ = _make_orch(pred_raises=RuntimeError("timeout"))
        r = orch.run("RELIANCE")
        self.assertFalse(r.success)
        self.assertIsNotNone(r.error)
        self.assertIn("timeout", r.error.lower())
        self.assertEqual(r.confidence, "Low")
        self.assertEqual(r.risk_score, 5)
        self.assertEqual(r.direction, "NEUTRAL")

    def test_error_result_never_raises(self):
        orch, _, _, _ = _make_orch(pred_raises=Exception("catastrophic"))
        r = orch.run("RELIANCE")
        self.assertIsInstance(r, OrchestratorResult)

    def test_performance_failure_is_non_fatal(self):
        pred = _make_mock_pred()
        orch, _, _, performance = _make_orch(pred=pred)
        performance.get_performance.side_effect = Exception("cache miss")
        r = orch.run("RELIANCE")
        self.assertTrue(r.success)

    def test_pipeline_ms_is_positive(self):
        pred = _make_mock_pred()
        orch, _, _, _ = _make_orch(pred=pred)
        r = orch.run("RELIANCE")
        self.assertGreater(r.pipeline_ms, 0)

    def test_to_dict_required_contract(self):
        pred = _make_mock_pred()
        orch, _, _, _ = _make_orch(pred=pred)
        d = orch.run("RELIANCE").to_dict()
        for key in ("stock","bullish_probability","bearish_probability",
                    "confidence","risk_score","explanation","timestamp"):
            self.assertIn(key, d)
        self.assertIsInstance(d["bullish_probability"], float)
        self.assertIsInstance(d["bearish_probability"], float)
        self.assertIsInstance(d["risk_score"], int)
        self.assertIsInstance(d["timestamp"], str)

    def test_force_refresh_passed_to_pipeline(self):
        pred = _make_mock_pred()
        orch, pipeline, _, _ = _make_orch(pred=pred)
        orch.run("RELIANCE", force_refresh=True)
        pipeline.get_feature_df.assert_called_with(force_refresh=True)

    def test_bear_is_complement_of_bull(self):
        pred = _make_mock_pred(bull=0.63)
        orch, _, _, _ = _make_orch(pred=pred)
        r = orch.run("RELIANCE")
        self.assertAlmostEqual(r.bullish_probability + r.bearish_probability, 1.0, places=4)


# ---------------------------------------------------------------------------
# SystemOrchestrator.run_batch()
# ---------------------------------------------------------------------------

class TestOrchestratorBatch(unittest.TestCase):

    def test_batch_one_result_per_symbol(self):
        orch, _, predictor, _ = _make_orch()
        predictor.predict.side_effect = lambda s: _make_mock_pred(symbol=s)
        results = orch.run_batch(["RELIANCE", "TCS", "INFY"])
        self.assertEqual(len(results), 3)

    def test_batch_defaults_to_config_universe(self):
        orch, _, predictor, _ = _make_orch()
        predictor.predict.side_effect = lambda s: _make_mock_pred(symbol=s)
        results = orch.run_batch()
        self.assertEqual(len(results), 2)  # config has ["RELIANCE","TCS"]

    def test_batch_partial_failure_continues(self):
        call_n = [0]
        def side(s):
            call_n[0] += 1
            if call_n[0] == 2:
                raise RuntimeError("Symbol failed")
            return _make_mock_pred(symbol=s)
        orch, _, predictor, _ = _make_orch()
        predictor.predict.side_effect = side
        results = orch.run_batch(["RELIANCE", "TCS", "INFY"])
        self.assertEqual(len(results), 3)
        self.assertEqual(sum(1 for r in results if r.success), 2)
        self.assertEqual(sum(1 for r in results if not r.success), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
