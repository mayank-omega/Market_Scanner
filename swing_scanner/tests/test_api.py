"""
tests/test_api.py
==================
Unit + integration tests for the FastAPI backend.

Uses TestClient (synchronous) — no live network calls.
All external dependencies (ModelRegistry, DataPipeline) are mocked.
"""
from __future__ import annotations

import sys
from datetime import date
from unittest.mock import MagicMock, patch

# Mock yfinance before any swing_scanner import
if "yfinance" not in sys.modules:
    sys.modules["yfinance"] = MagicMock()

import pandas as pd
import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_feature_df() -> pd.DataFrame:
    """Minimal feature DataFrame that satisfies the prediction service."""
    import numpy as np
    idx = pd.date_range("2024-01-01", periods=30, freq="B")
    rng = np.random.default_rng(42)
    df  = pd.DataFrame({
        "reliance_close":          rng.uniform(2000, 2500, 30),
        "reliance_rsi_14":         rng.uniform(30, 70, 30),
        "reliance_macd_12_26":     rng.normal(0, 5, 30),
        "reliance_macd_hist_12_26_9": rng.normal(0, 2, 30),
        "reliance_atr_14":         rng.uniform(20, 60, 30),
        "reliance_momentum_3d":    rng.normal(0, 1, 30),
        "reliance_momentum_5d":    rng.normal(0, 1.5, 30),
        "reliance_volume_spike_20": rng.uniform(0.5, 3, 30),
        "reliance_trend_strength": rng.uniform(-1, 1, 30),
        "reliance_volatility_score": rng.uniform(0, 1, 30),
        "sp500_daily_return":      rng.normal(0, 0.5, 30),
        "crude_oil_daily_return":  rng.normal(0, 1, 30),
        "usdinr_daily_return":     rng.normal(0, 0.2, 30),
        "india_vix_zscore":        rng.normal(0, 1, 30),
        "global_market_bias":      rng.uniform(-1, 1, 30),
    }, index=idx)
    return df


def _make_mock_registry(has_model: bool = False) -> MagicMock:
    registry = MagicMock()
    registry.is_loaded = has_model
    registry.get_model.return_value = None
    registry.get_meta.return_value  = None
    registry.has_model.return_value = has_model
    return registry


def _make_mock_pipeline() -> MagicMock:
    pipeline = MagicMock()
    pipeline.get_feature_df.return_value = _make_feature_df()
    pipeline.get_available_symbols.return_value = ["RELIANCE.NS", "TCS.NS"]
    return pipeline


@pytest.fixture
def client():
    """TestClient with all heavy dependencies mocked."""
    from swing_scanner.api.app import create_app
    from swing_scanner.api import dependencies

    app = create_app()

    mock_registry = _make_mock_registry()
    mock_pipeline = _make_mock_pipeline()

    # Override singletons
    import swing_scanner.api.dependencies.deps as deps_module
    deps_module._model_registry = mock_registry
    deps_module._data_pipeline  = mock_pipeline

    with TestClient(app) as c:
        yield c

    # Cleanup
    deps_module._model_registry = None
    deps_module._data_pipeline  = None


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200

    def test_health_fields(self, client):
        data = client.get("/health").json()
        assert "status"       in data
        assert "version"      in data
        assert "model_loaded" in data
        assert "uptime_secs"  in data

    def test_health_status_ok(self, client):
        assert client.get("/health").json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------

class TestRoot:
    def test_root_200(self, client):
        assert client.get("/").status_code == 200

    def test_root_has_docs(self, client):
        assert "docs" in client.get("/").json()


# ---------------------------------------------------------------------------
# /scan
# ---------------------------------------------------------------------------

class TestScan:
    def test_scan_200(self, client):
        r = client.get("/scan")
        assert r.status_code == 200

    def test_scan_response_shape(self, client):
        data = client.get("/scan").json()
        assert "results"       in data
        assert "total_scanned" in data
        assert "as_of_date"    in data

    def test_scan_top_n_respected(self, client):
        data = client.get("/scan?top_n=1").json()
        assert len(data["results"]) <= 1

    def test_scan_invalid_top_n(self, client):
        assert client.get("/scan?top_n=0").status_code == 422

    def test_scan_invalid_top_n_too_large(self, client):
        assert client.get("/scan?top_n=999").status_code == 422

    def test_scan_min_confidence_filter(self, client):
        # With min_confidence=1.0 nothing should pass (neutral model returns 0.5)
        data = client.get("/scan?min_confidence=1.0").json()
        assert len(data["results"]) == 0

    def test_scan_sort_by_symbol(self, client):
        r = client.get("/scan?sort_by=symbol&min_confidence=0.0")
        assert r.status_code == 200

    def test_scan_direction_filter(self, client):
        r = client.get("/scan?direction=BULLISH&min_confidence=0.0")
        assert r.status_code == 200
        for entry in r.json()["results"]:
            assert entry["direction"] == "BULLISH"


# ---------------------------------------------------------------------------
# /predict/{stock}
# ---------------------------------------------------------------------------

class TestPredict:
    def test_predict_200(self, client):
        r = client.get("/predict/RELIANCE")
        assert r.status_code == 200

    def test_predict_with_ns_suffix(self, client):
        r = client.get("/predict/RELIANCE.NS")
        assert r.status_code == 200

    def test_predict_response_fields(self, client):
        data = client.get("/predict/RELIANCE").json()
        assert "symbol"              in data
        assert "direction"           in data
        assert "bullish_probability" in data
        assert "confidence_level"    in data
        assert "technicals"          in data
        assert "macro"               in data
        assert "model_version"       in data

    def test_predict_probability_bounded(self, client):
        data = client.get("/predict/RELIANCE").json()
        prob = data["bullish_probability"]
        assert 0.0 <= prob <= 1.0

    def test_predict_confidence_score_bounded(self, client):
        data = client.get("/predict/RELIANCE").json()
        assert 0.0 <= data["confidence_score"] <= 1.0

    def test_predict_risk_score_bounded(self, client):
        data = client.get("/predict/RELIANCE").json()
        assert 1 <= data["risk_score"] <= 5

    def test_predict_direction_valid(self, client):
        data = client.get("/predict/RELIANCE").json()
        assert data["direction"] in ("BULLISH", "BEARISH", "NEUTRAL")

    def test_predict_no_model_returns_neutral(self, client):
        data = client.get("/predict/RELIANCE").json()
        # Without a trained model the service returns 0.5
        assert data["model_version"] == "no_model"

    def test_predict_technicals_present(self, client):
        data = client.get("/predict/RELIANCE").json()
        t = data["technicals"]
        assert "rsi_14"  in t
        assert "atr_14"  in t

    def test_predict_macro_present(self, client):
        data = client.get("/predict/RELIANCE").json()
        m = data["macro"]
        assert "global_market_bias" in m


# ---------------------------------------------------------------------------
# /performance
# ---------------------------------------------------------------------------

class TestPerformance:
    def test_performance_200(self, client):
        r = client.get("/performance")
        assert r.status_code == 200

    def test_performance_fields(self, client):
        data = client.get("/performance").json()
        assert "total_return_pct"      in data
        assert "sharpe_ratio"          in data
        assert "win_rate"              in data
        assert "max_drawdown_pct"      in data
        assert "per_symbol"            in data

    def test_performance_empty_when_no_cache(self, client):
        # No cache file exists in test env — returns empty metrics (not error)
        r = client.get("/performance")
        assert r.status_code == 200
        data = r.json()
        assert data["total_trades"] >= 0


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

class TestSchemaValidation:
    def test_scan_entry_rank_positive(self, client):
        data = client.get("/scan?min_confidence=0.0").json()
        for e in data["results"]:
            assert e["rank"] >= 1

    def test_scan_results_sorted_by_confidence(self, client):
        data = client.get("/scan?sort_by=confidence&min_confidence=0.0").json()
        scores = [e["confidence_score"] for e in data["results"]]
        assert scores == sorted(scores, reverse=True)
