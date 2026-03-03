"""Unit tests for Layer 4 – ML Prediction.

Run with:
    pytest swing_scanner/tests/test_layer4_ml.py -v

All tests use synthetic DataFrames and temporary directories – no real
market data or network access required.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from swing_scanner.config.ml_settings import MLConfig
from swing_scanner.core.ml_exceptions import (
    FeatureValidationError,
    InsufficientDataError,
    ModelNotFoundError,
    ModelPredictionError,
)
from swing_scanner.core.ml_models import (
    EvaluationMetrics,
    FeatureImportance,
    PredictionBatch,
    SwingPrediction,
    TrainingResult,
)
from swing_scanner.services.ml.predictor import ModelPredictor
from swing_scanner.services.ml.trainer import ModelTrainer
from swing_scanner.services.ml.utils import (
    build_target,
    extract_feature_columns,
    sanitise_symbol,
)

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

SYMBOL = "reliance"
N_ROWS = 300


def _make_feature_df(
    symbol: str = SYMBOL,
    n: int = N_ROWS,
    seed: int = 42,
    close_trend: float = 0.001,
) -> pd.DataFrame:
    """Generate a synthetic feature DataFrame that mirrors Layer 3 output."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n, freq="B")

    close = 2000.0 * np.cumprod(1 + rng.normal(close_trend, 0.015, n))

    data = {
        f"{symbol}_close": close,
        f"{symbol}_rsi_14": rng.uniform(20, 80, n),
        f"{symbol}_macd_12_26": rng.normal(0, 5, n),
        f"{symbol}_atr_14": rng.uniform(10, 50, n),
        f"{symbol}_momentum_3d": rng.normal(0, 0.02, n),
        f"{symbol}_momentum_5d": rng.normal(0, 0.03, n),
        f"{symbol}_volume_spike_20": rng.uniform(0.5, 2.0, n),
        f"{symbol}_trend_strength": rng.uniform(0, 1, n),
        f"{symbol}_volatility_score": rng.uniform(0, 1, n),
        # Macro columns (no symbol prefix)
        "sp500_daily_return": rng.normal(0, 0.01, n),
        "crude_oil_daily_return": rng.normal(0, 0.015, n),
        "usdinr_daily_return": rng.normal(0, 0.005, n),
        "india_vix_zscore": rng.normal(0, 1, n),
        "global_market_bias": rng.uniform(-1, 1, n),
    }
    return pd.DataFrame(data, index=idx)


@pytest.fixture
def feature_df() -> pd.DataFrame:
    return _make_feature_df()


@pytest.fixture
def tmp_config(tmp_path: Path) -> MLConfig:
    cfg = MLConfig()
    cfg.model_dir = tmp_path / "models"
    cfg.min_rows_for_training = 60
    cfg.n_splits = 3
    return cfg


@pytest.fixture
def trainer(tmp_config: MLConfig) -> ModelTrainer:
    return ModelTrainer(tmp_config)


@pytest.fixture
def predictor(tmp_config: MLConfig) -> ModelPredictor:
    return ModelPredictor(tmp_config)


# ─────────────────────────────────────────────────────────────────────────────
# Utils tests
# ─────────────────────────────────────────────────────────────────────────────


class TestSanitiseSymbol:
    def test_uppercase_lowercased(self):
        assert sanitise_symbol("RELIANCE") == "reliance"

    def test_ns_suffix_stripped(self):
        assert sanitise_symbol("TCS.NS") == "tcs"

    def test_spaces_replaced(self):
        assert sanitise_symbol("STATE BANK") == "state_bank"

    def test_hyphens_replaced(self):
        assert sanitise_symbol("HDFC-BANK") == "hdfc_bank"


class TestBuildTarget:
    def test_shape(self, feature_df):
        target = build_target(feature_df, f"{SYMBOL}_close", forward_days=3)
        assert len(target) == len(feature_df)

    def test_last_rows_nan(self, feature_df):
        target = build_target(feature_df, f"{SYMBOL}_close", forward_days=3)
        assert target.iloc[-3:].isna().all()
        assert target.iloc[:-3].notna().all()

    def test_binary_values(self, feature_df):
        target = build_target(feature_df, f"{SYMBOL}_close", forward_days=3)
        valid = target.dropna()
        assert set(valid.unique()).issubset({0.0, 1.0})

    def test_rising_close_gives_ones(self):
        prices = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0])
        df = pd.DataFrame({"sym_close": prices})
        target = build_target(df, "sym_close", forward_days=1)
        # All valid rows should be 1 (each day is higher than the next)
        assert target.iloc[0] == 1.0

    def test_falling_close_gives_zeros(self):
        prices = pd.Series([104.0, 103.0, 102.0, 101.0, 100.0])
        df = pd.DataFrame({"sym_close": prices})
        target = build_target(df, "sym_close", forward_days=1)
        assert target.iloc[0] == 0.0


class TestExtractFeatureColumns:
    def test_symbol_cols_included(self, feature_df):
        cols = extract_feature_columns(feature_df, SYMBOL, drop_cols=())
        assert f"{SYMBOL}_rsi_14" in cols

    def test_close_col_excluded_by_drop(self, feature_df):
        cols = extract_feature_columns(feature_df, SYMBOL, drop_cols=("close",))
        assert f"{SYMBOL}_close" not in cols

    def test_macro_cols_included(self, feature_df):
        cols = extract_feature_columns(feature_df, SYMBOL, drop_cols=())
        assert "sp500_daily_return" in cols
        assert "india_vix_zscore" in cols

    def test_other_symbol_excluded(self):
        df = _make_feature_df("tcs")
        df2 = _make_feature_df("infy")
        combined = pd.concat([df, df2], axis=1)
        cols = extract_feature_columns(combined, "tcs", drop_cols=())
        assert not any(c.startswith("infy_") for c in cols)


# ─────────────────────────────────────────────────────────────────────────────
# ML Config tests
# ─────────────────────────────────────────────────────────────────────────────


class TestMLConfig:
    def test_defaults(self):
        cfg = MLConfig()
        assert cfg.forward_days == 3
        assert cfg.n_splits == 5
        assert cfg.model_backend == "xgboost"

    def test_model_dir_type(self):
        cfg = MLConfig()
        assert isinstance(cfg.model_dir, Path)

    def test_xgb_params_present(self):
        cfg = MLConfig()
        assert "n_estimators" in cfg.xgb_params
        assert cfg.xgb_params["objective"] == "binary:logistic"

    def test_lgbm_params_present(self):
        cfg = MLConfig()
        assert "n_estimators" in cfg.lgbm_params
        assert cfg.lgbm_params["objective"] == "binary"


# ─────────────────────────────────────────────────────────────────────────────
# Data-model tests
# ─────────────────────────────────────────────────────────────────────────────


class TestEvaluationMetrics:
    def test_str(self):
        m = EvaluationMetrics(0.6, 0.7, 0.5, 0.65, 200, 5)
        assert "accuracy" in str(m)


class TestFeatureImportance:
    def test_top_n(self):
        fi = FeatureImportance("rel", {"a": 0.1, "b": 0.5, "c": 0.4})
        top = fi.top_n(2)
        assert list(top.keys()) == ["b", "c"]

    def test_top_n_larger_than_features(self):
        fi = FeatureImportance("rel", {"a": 0.3})
        assert len(fi.top_n(10)) == 1


class TestSwingPrediction:
    def test_direction_bullish(self):
        p = SwingPrediction("rel", 0.7, 0.3, "BULLISH", 0.7, "v1")
        assert "BULLISH" in str(p)

    def test_confidence_is_max(self):
        p = SwingPrediction("rel", 0.3, 0.7, "BEARISH", 0.7, "v1")
        assert p.confidence == 0.7


class TestPredictionBatch:
    def _make_batch(self) -> PredictionBatch:
        return PredictionBatch(
            predictions=[
                SwingPrediction("a", 0.8, 0.2, "BULLISH", 0.8, "v1"),
                SwingPrediction("b", 0.4, 0.6, "BEARISH", 0.6, "v1"),
                SwingPrediction("c", 0.9, 0.1, "BULLISH", 0.9, "v1"),
            ]
        )

    def test_bullish_symbols(self):
        batch = self._make_batch()
        assert set(batch.bullish_symbols()) == {"a", "c"}

    def test_bearish_symbols(self):
        batch = self._make_batch()
        assert batch.bearish_symbols() == ["b"]

    def test_top_bullish_ordering(self):
        batch = self._make_batch()
        top = batch.top_bullish(2)
        assert top[0].symbol == "c"  # 0.9 > 0.8

    def test_top_bearish(self):
        batch = self._make_batch()
        assert batch.top_bearish(1)[0].symbol == "b"


# ─────────────────────────────────────────────────────────────────────────────
# ModelTrainer tests
# ─────────────────────────────────────────────────────────────────────────────


class TestModelTrainerXGBoost:
    def test_train_returns_result(self, trainer, feature_df):
        pytest.importorskip("xgboost")
        result = trainer.train(feature_df, SYMBOL)
        assert isinstance(result, TrainingResult)
        assert result.symbol == SYMBOL

    def test_model_saved_to_disk(self, trainer, feature_df, tmp_config):
        pytest.importorskip("xgboost")
        result = trainer.train(feature_df, SYMBOL)
        assert Path(result.model_path).exists()

    def test_metadata_json_saved(self, trainer, feature_df, tmp_config):
        pytest.importorskip("xgboost")
        result = trainer.train(feature_df, SYMBOL)
        json_path = Path(result.model_path).with_suffix(".json")
        assert json_path.exists()
        meta = json.loads(json_path.read_text())
        assert meta["symbol"] == SYMBOL
        assert meta["forward_days"] == 3

    def test_latest_txt_updated(self, trainer, feature_df, tmp_config):
        pytest.importorskip("xgboost")
        result = trainer.train(feature_df, SYMBOL)
        latest_path = tmp_config.model_dir / SYMBOL / "latest.txt"
        assert latest_path.read_text().strip() == result.model_version

    def test_metrics_populated(self, trainer, feature_df):
        pytest.importorskip("xgboost")
        result = trainer.train(feature_df, SYMBOL)
        m = result.metrics
        assert 0.0 <= m.accuracy <= 1.0
        assert 0.0 <= m.roc_auc <= 1.0
        assert m.n_folds == 3  # n_splits=3 in fixture

    def test_feature_importance_present(self, trainer, feature_df):
        pytest.importorskip("xgboost")
        result = trainer.train(feature_df, SYMBOL)
        assert len(result.feature_importance.importances) > 0
        total = sum(result.feature_importance.importances.values())
        assert abs(total - 1.0) < 1e-6

    def test_feature_names_stored(self, trainer, feature_df):
        pytest.importorskip("xgboost")
        result = trainer.train(feature_df, SYMBOL)
        assert len(result.feature_names) > 0
        assert f"{SYMBOL}_rsi_14" in result.feature_names

    def test_version_format(self, trainer, feature_df):
        pytest.importorskip("xgboost")
        result = trainer.train(feature_df, SYMBOL)
        # e.g. 20240315T083000Z
        assert len(result.model_version) == 16
        assert result.model_version.endswith("Z")

    def test_two_trains_two_versions(self, trainer, feature_df, tmp_config):
        pytest.importorskip("xgboost")
        r1 = trainer.train(feature_df, SYMBOL)
        r2 = trainer.train(feature_df, SYMBOL)
        assert r1.model_version != r2.model_version

    def test_symbol_case_insensitive(self, trainer, feature_df):
        pytest.importorskip("xgboost")
        result = trainer.train(feature_df, "RELIANCE")
        assert result.symbol == "reliance"

    def test_insufficient_data_raises(self, tmp_config, feature_df):
        pytest.importorskip("xgboost")
        tmp_config.min_rows_for_training = 5000
        trainer = ModelTrainer(tmp_config)
        with pytest.raises(InsufficientDataError):
            trainer.train(feature_df, SYMBOL)

    def test_missing_close_col_raises(self, trainer):
        pytest.importorskip("xgboost")
        df = pd.DataFrame({"reliance_rsi_14": [1, 2, 3]})
        with pytest.raises(FeatureValidationError):
            trainer.train(df, SYMBOL)

    def test_missing_feature_cols_raises(self, trainer):
        pytest.importorskip("xgboost")
        # Only close column – no features after dropping
        df = pd.DataFrame({"reliance_close": np.linspace(100, 200, 200)})
        with pytest.raises((FeatureValidationError, InsufficientDataError)):
            trainer.train(df, SYMBOL)

    def test_train_all_skips_bad_symbol(self, trainer, feature_df):
        pytest.importorskip("xgboost")
        results = trainer.train_all(feature_df, symbols=[SYMBOL, "nonexistent_xyz"])
        assert SYMBOL in results
        assert "nonexistent_xyz" not in results


class TestModelTrainerLightGBM:
    def test_lgbm_backend(self, tmp_path, feature_df):
        pytest.importorskip("lightgbm")
        cfg = MLConfig()
        cfg.model_dir = tmp_path / "models"
        cfg.model_backend = "lightgbm"
        cfg.n_splits = 3
        cfg.min_rows_for_training = 60
        trainer = ModelTrainer(cfg)
        result = trainer.train(feature_df, SYMBOL)
        assert isinstance(result, TrainingResult)


# ─────────────────────────────────────────────────────────────────────────────
# ModelPredictor tests
# ─────────────────────────────────────────────────────────────────────────────


class TestModelPredictor:
    @pytest.fixture(autouse=True)
    def _train_model(self, trainer, feature_df):
        """Ensure a trained model exists before each predictor test."""
        pytest.importorskip("xgboost")
        trainer.train(feature_df, SYMBOL)

    def test_predict_returns_prediction(self, predictor, feature_df):
        result = predictor.predict(feature_df, SYMBOL)
        assert isinstance(result, SwingPrediction)

    def test_probabilities_sum_to_one(self, predictor, feature_df):
        result = predictor.predict(feature_df, SYMBOL)
        assert abs(result.bullish_probability + result.bearish_probability - 1.0) < 1e-5

    def test_direction_matches_probability(self, predictor, feature_df):
        result = predictor.predict(feature_df, SYMBOL)
        if result.bullish_probability >= 0.5:
            assert result.predicted_direction == "BULLISH"
        else:
            assert result.predicted_direction == "BEARISH"

    def test_confidence_is_max_prob(self, predictor, feature_df):
        result = predictor.predict(feature_df, SYMBOL)
        assert result.confidence == max(
            result.bullish_probability, result.bearish_probability
        )

    def test_model_version_in_result(self, predictor, feature_df):
        result = predictor.predict(feature_df, SYMBOL)
        assert result.model_version != ""

    def test_latest_version_resolves(self, predictor):
        v = predictor.latest_version(SYMBOL)
        assert v is not None and len(v) > 0

    def test_list_versions_returns_list(self, predictor):
        versions = predictor.list_versions(SYMBOL)
        assert isinstance(versions, list)
        assert len(versions) >= 1

    def test_no_model_raises(self, predictor, feature_df):
        with pytest.raises(ModelNotFoundError):
            predictor.predict(feature_df, "nosuchsymbol")

    def test_missing_features_raises(self, predictor):
        df = pd.DataFrame({"other_col": [1.0, 2.0, 3.0]})
        with pytest.raises((FeatureValidationError, ModelNotFoundError)):
            predictor.predict(df, SYMBOL)

    def test_predict_all_batch(self, predictor, feature_df):
        batch = predictor.predict_all(feature_df, symbols=[SYMBOL, "ghost"])
        assert isinstance(batch, PredictionBatch)
        # "ghost" has no model – should be skipped
        assert any(p.symbol == SYMBOL for p in batch.predictions)
        assert not any(p.symbol == "ghost" for p in batch.predictions)

    def test_predict_upper_lower_case(self, predictor, feature_df):
        r1 = predictor.predict(feature_df, SYMBOL.upper())
        r2 = predictor.predict(feature_df, SYMBOL.lower())
        assert r1.predicted_direction == r2.predicted_direction

    def test_cache_reuse(self, predictor, feature_df):
        """Second prediction should reuse the in-memory cache."""
        from swing_scanner.services.ml import predictor as pred_module

        initial_cache_size = len(pred_module._MODEL_CACHE)
        predictor.predict(feature_df, SYMBOL)
        predictor.predict(feature_df, SYMBOL)
        assert len(pred_module._MODEL_CACHE) == initial_cache_size + 1  # only loaded once


# ─────────────────────────────────────────────────────────────────────────────
# Integration: train → predict round-trip
# ─────────────────────────────────────────────────────────────────────────────


class TestTrainPredictRoundTrip:
    def test_end_to_end(self, tmp_path):
        pytest.importorskip("xgboost")
        cfg = MLConfig()
        cfg.model_dir = tmp_path / "models"
        cfg.n_splits = 3
        cfg.min_rows_for_training = 60

        df = _make_feature_df(SYMBOL, n=300)

        trainer = ModelTrainer(cfg)
        train_result = trainer.train(df, SYMBOL)
        assert isinstance(train_result, TrainingResult)

        predictor = ModelPredictor(cfg)
        prediction = predictor.predict(df, SYMBOL)

        assert isinstance(prediction, SwingPrediction)
        assert prediction.symbol == SYMBOL
        assert 0.0 <= prediction.bullish_probability <= 1.0
        assert 0.0 <= prediction.bearish_probability <= 1.0
        assert prediction.predicted_direction in {"BULLISH", "BEARISH"}

    def test_multi_symbol(self, tmp_path):
        pytest.importorskip("xgboost")
        cfg = MLConfig()
        cfg.model_dir = tmp_path / "models"
        cfg.n_splits = 3
        cfg.min_rows_for_training = 60

        symbols = ["reliance", "tcs", "infy"]
        dfs = [_make_feature_df(s, n=300, seed=i) for i, s in enumerate(symbols)]
        unified = pd.concat(dfs, axis=1)

        trainer = ModelTrainer(cfg)
        train_results = trainer.train_all(unified, symbols)
        assert len(train_results) == len(symbols)

        predictor = ModelPredictor(cfg)
        batch = predictor.predict_all(unified, symbols)
        assert len(batch.predictions) == len(symbols)
