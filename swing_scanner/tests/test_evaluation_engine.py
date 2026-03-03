"""
tests/test_evaluation_engine.py
================================
Unit tests for the Automatic Evaluation Engine.

All tests use an in-memory SQLite database and mock price fetching —
no real network access or disk I/O required.

Run with:
    pytest swing_scanner/tests/test_evaluation_engine.py -v
"""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from typing import List, Optional
from unittest.mock import MagicMock, patch

import pytest

from swing_scanner.config.evaluation_config import EvaluationConfig
from swing_scanner.core.evaluation_exceptions import (
    DatabaseError,
    DuplicatePredictionError,
    OutcomeAlreadyRecordedError,
    PriceFetchError,
)
from swing_scanner.core.evaluation_models import (
    EvaluationSummary,
    OutcomeRecord,
    PredictionRecord,
    RollingMetrics,
)
from swing_scanner.services.evaluation.database_manager import DatabaseManager
from swing_scanner.services.evaluation.evaluation_service import EvaluationService


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_config(tmp_path):
    return EvaluationConfig(
        db_path=tmp_path / "test_eval.db",
        horizon_days=3,
        metric_windows=[30],
    )


@pytest.fixture
def db(tmp_config):
    return DatabaseManager(tmp_config)


@pytest.fixture
def svc(tmp_config):
    return EvaluationService(config=tmp_config)


def _pred(
    symbol:    str   = "RELIANCE",
    pred_date: date  = date(2024, 1, 10),
    direction: str   = "BULLISH",
    bull_prob: float = 0.75,
    conf:      str   = "High",
    conf_score: float = 0.75,
    risk:      int   = 3,
    model_ver: str   = "20240110T090000Z",
    horizon:   int   = 3,
) -> PredictionRecord:
    return PredictionRecord(
        id                  = None,
        prediction_date     = pred_date,
        symbol              = symbol,
        predicted_direction = direction,
        bullish_probability = bull_prob,
        bearish_probability = round(1 - bull_prob, 6),
        confidence_level    = conf,
        confidence_score    = conf_score,
        risk_score          = risk,
        model_version       = model_ver,
        horizon_days        = horizon,
    )


def _outcome(
    prediction_id:       int   = 1,
    symbol:              str   = "RELIANCE",
    pred_date:           date  = date(2024, 1, 10),
    eval_date:           date  = date(2024, 1, 13),
    predicted_direction: str   = "BULLISH",
    actual_direction:    str   = "BULLISH",
    price_entry:         float = 2000.0,
    price_exit:          float = 2050.0,
    conf:                str   = "High",
    conf_score:          float = 0.75,
    risk:                int   = 3,
) -> OutcomeRecord:
    chg = (price_exit - price_entry) / price_entry * 100
    return OutcomeRecord(
        id                  = None,
        prediction_id       = prediction_id,
        symbol              = symbol,
        prediction_date     = pred_date,
        evaluation_date     = eval_date,
        predicted_direction = predicted_direction,
        actual_direction    = actual_direction,
        price_at_prediction = price_entry,
        price_at_evaluation = price_exit,
        price_change_pct    = round(chg, 4),
        is_correct          = (predicted_direction == actual_direction),
        confidence_level    = conf,
        confidence_score    = conf_score,
        risk_score          = risk,
    )


# ─────────────────────────────────────────────────────────────────────────────
# DatabaseManager — schema tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDatabaseSchema:
    def test_db_file_created(self, tmp_config):
        DatabaseManager(tmp_config)
        assert tmp_config.db_path.exists()

    def test_tables_exist(self, db, tmp_config):
        conn = sqlite3.connect(str(tmp_config.db_path))
        tables = {
            r[0] for r in
            conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        conn.close()
        assert "predictions"        in tables
        assert "outcomes"           in tables
        assert "metrics_snapshots"  in tables
        assert "schema_version"     in tables

    def test_schema_version_recorded(self, db, tmp_config):
        conn = sqlite3.connect(str(tmp_config.db_path))
        row = conn.execute(
            "SELECT version FROM schema_version ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        conn.close()
        assert row is not None
        assert row[0] == 1


# ─────────────────────────────────────────────────────────────────────────────
# DatabaseManager — prediction CRUD
# ─────────────────────────────────────────────────────────────────────────────

class TestPredictionCRUD:
    def test_save_and_retrieve_prediction(self, db):
        rec = _pred()
        new_id = db.save_prediction(rec)
        assert isinstance(new_id, int) and new_id > 0

        fetched = db.get_prediction_by_id(new_id)
        assert fetched is not None
        assert fetched.symbol == "RELIANCE"
        assert fetched.predicted_direction == "BULLISH"

    def test_duplicate_raises(self, db):
        db.save_prediction(_pred())
        with pytest.raises(DuplicatePredictionError):
            db.save_prediction(_pred())

    def test_bulk_save_skips_duplicates(self, db):
        ids = db.save_predictions_bulk([_pred(), _pred()])
        assert len(ids) == 1   # second is duplicate → skipped

    def test_evaluation_date_computed(self, db):
        rec = _pred(pred_date=date(2024, 1, 10), horizon=3)
        new_id = db.save_prediction(rec)
        fetched = db.get_prediction_by_id(new_id)
        assert fetched.evaluation_date == date(2024, 1, 13)

    def test_get_predictions_for_symbol(self, db):
        db.save_prediction(_pred(symbol="RELIANCE", model_ver="v1"))
        db.save_prediction(_pred(symbol="TCS",      model_ver="v1"))
        preds = db.get_predictions_for_symbol("RELIANCE")
        assert len(preds) == 1
        assert preds[0].symbol == "RELIANCE"

    def test_get_pending_evaluations_returns_due(self, db):
        db.save_prediction(_pred(pred_date=date(2024, 1, 1), model_ver="v1"))   # due
        db.save_prediction(_pred(pred_date=date(2099, 1, 1), model_ver="v2"))   # future
        pending = db.get_pending_evaluations(as_of=date(2024, 1, 10))
        assert len(pending) == 1
        assert pending[0].prediction_date == date(2024, 1, 1)

    def test_get_pending_excludes_evaluated(self, db):
        new_id = db.save_prediction(_pred(pred_date=date(2024, 1, 1)))
        db.save_outcome(_outcome(prediction_id=new_id))
        pending = db.get_pending_evaluations(as_of=date(2024, 1, 10))
        assert len(pending) == 0

    def test_count_pending(self, db):
        db.save_prediction(_pred(pred_date=date(2099, 1, 1), model_ver="future"))
        assert db.count_pending(as_of=date.today()) == 1

    def test_nonexistent_prediction_returns_none(self, db):
        assert db.get_prediction_by_id(99999) is None


# ─────────────────────────────────────────────────────────────────────────────
# DatabaseManager — outcome CRUD
# ─────────────────────────────────────────────────────────────────────────────

class TestOutcomeCRUD:
    def test_save_and_retrieve_outcome(self, db):
        pred_id = db.save_prediction(_pred())
        out_id  = db.save_outcome(_outcome(prediction_id=pred_id))
        assert isinstance(out_id, int) and out_id > 0

        outcomes = db.get_outcomes(symbol="RELIANCE")
        assert len(outcomes) == 1
        assert outcomes[0].is_correct is True

    def test_duplicate_outcome_raises(self, db):
        pred_id = db.save_prediction(_pred())
        db.save_outcome(_outcome(prediction_id=pred_id))
        with pytest.raises(OutcomeAlreadyRecordedError):
            db.save_outcome(_outcome(prediction_id=pred_id))

    def test_outcome_filter_by_symbol(self, db):
        id1 = db.save_prediction(_pred(symbol="RELIANCE", model_ver="v1"))
        id2 = db.save_prediction(_pred(symbol="TCS",      model_ver="v1"))
        db.save_outcome(_outcome(prediction_id=id1, symbol="RELIANCE"))
        db.save_outcome(_outcome(prediction_id=id2, symbol="TCS",
                                 pred_date=date(2024, 1, 10),
                                 eval_date=date(2024, 1, 13)))
        outcomes = db.get_outcomes(symbol="TCS")
        assert len(outcomes) == 1

    def test_outcome_is_correct_false(self, db):
        pred_id = db.save_prediction(
            _pred(direction="BULLISH")
        )
        out = _outcome(
            prediction_id=pred_id,
            predicted_direction="BULLISH",
            actual_direction="BEARISH",
            price_entry=2000.0,
            price_exit=1950.0,
        )
        db.save_outcome(out)
        outcomes = db.get_outcomes()
        assert outcomes[0].is_correct is False


# ─────────────────────────────────────────────────────────────────────────────
# DatabaseManager — metrics computation
# ─────────────────────────────────────────────────────────────────────────────

class TestMetricsComputation:
    def _seed_outcomes(self, db, n_correct: int, n_wrong: int,
                       symbol: str = "RELIANCE",
                       conf_level: str = "High") -> None:
        """Insert a mix of correct and wrong outcomes."""
        counter = 0

        def _insert(direction: str, actual: str, price_exit: float) -> None:
            nonlocal counter
            counter += 1
            pred = _pred(
                symbol=symbol, direction=direction,
                model_ver=f"v{counter}",
                pred_date=date(2024, 1, counter),
                conf=conf_level,
            )
            pred_id = db.save_prediction(pred)
            db.save_outcome(_outcome(
                prediction_id=pred_id, symbol=symbol,
                pred_date=date(2024, 1, counter),
                eval_date=date(2024, 1, counter) + timedelta(days=3),
                predicted_direction=direction,
                actual_direction=actual,
                price_exit=price_exit,
                conf=conf_level,
            ))

        for _ in range(n_correct):
            _insert("BULLISH", "BULLISH", 2050.0)
        for _ in range(n_wrong):
            _insert("BULLISH", "BEARISH", 1950.0)

    def test_accuracy_computed(self, db):
        self._seed_outcomes(db, n_correct=7, n_wrong=3)
        m = db.compute_rolling_metrics(window_days=30)
        assert m is not None
        assert abs(m.accuracy - 0.70) < 0.01

    def test_precision_computed(self, db):
        self._seed_outcomes(db, n_correct=6, n_wrong=4)
        m = db.compute_rolling_metrics(window_days=30)
        assert m.precision_score is not None
        assert 0.0 <= m.precision_score <= 1.0

    def test_recall_computed(self, db):
        self._seed_outcomes(db, n_correct=8, n_wrong=2)
        m = db.compute_rolling_metrics(window_days=30)
        assert m.recall_score is not None

    def test_high_conf_accuracy(self, db):
        self._seed_outcomes(db, n_correct=5, n_wrong=5, conf_level="High")
        m = db.compute_rolling_metrics(window_days=30)
        assert m.high_conf_accuracy is not None
        assert abs(m.high_conf_accuracy - 0.50) < 0.01

    def test_no_data_returns_none(self, db):
        m = db.compute_rolling_metrics(window_days=30)
        assert m is None

    def test_symbol_filter_isolation(self, db):
        self._seed_outcomes(db, n_correct=8, n_wrong=2, symbol="RELIANCE")
        self._seed_outcomes(db, n_correct=2, n_wrong=8, symbol="TCS")
        m_rel = db.compute_rolling_metrics(window_days=30, symbol="RELIANCE")
        m_tcs = db.compute_rolling_metrics(window_days=30, symbol="TCS")
        assert m_rel.accuracy > m_tcs.accuracy

    def test_metrics_snapshot_saved(self, db):
        self._seed_outcomes(db, n_correct=5, n_wrong=5)
        m = db.compute_rolling_metrics(window_days=30)
        snap_id = db.save_metrics_snapshot(m)
        assert isinstance(snap_id, int) and snap_id > 0

    def test_get_all_symbols(self, db):
        db.save_prediction(_pred(symbol="RELIANCE", model_ver="v1"))
        db.save_prediction(_pred(symbol="TCS",      model_ver="v1"))
        syms = db.get_all_symbols()
        assert "RELIANCE" in syms
        assert "TCS" in syms


# ─────────────────────────────────────────────────────────────────────────────
# EvaluationService tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEvaluationService:
    def test_store_prediction_returns_id(self, svc):
        new_id = svc.store_prediction(_pred())
        assert isinstance(new_id, int)

    def test_store_duplicate_returns_none(self, svc):
        svc.store_prediction(_pred())
        result = svc.store_prediction(_pred())
        assert result is None

    def test_store_predictions_bulk(self, svc):
        records = [
            _pred(symbol="RELIANCE", model_ver="v1"),
            _pred(symbol="TCS",      model_ver="v1"),
            _pred(symbol="INFY",     model_ver="v1"),
        ]
        ids = svc.store_predictions(records)
        assert len(ids) == 3

    @patch("swing_scanner.services.evaluation.evaluation_service.fetch_close_price")
    def test_run_evaluation_correct_prediction(self, mock_fetch, svc):
        pred = _pred(
            pred_date=date(2024, 1, 1),
            direction="BULLISH",
            model_ver="v_eval",
        )
        svc.store_prediction(pred)

        # entry=2000, exit=2100 → actual BULLISH → correct
        mock_fetch.side_effect = [2000.0, 2100.0]

        summary = svc.run_evaluation(as_of=date(2024, 1, 10))
        assert summary.evaluated_count == 1
        assert summary.skipped_count == 0

    @patch("swing_scanner.services.evaluation.evaluation_service.fetch_close_price")
    def test_run_evaluation_wrong_prediction(self, mock_fetch, svc):
        pred = _pred(
            pred_date=date(2024, 1, 1),
            direction="BULLISH",
            model_ver="v_wrong",
        )
        svc.store_prediction(pred)

        # price falls → actual BEARISH → wrong
        mock_fetch.side_effect = [2000.0, 1900.0]

        svc.run_evaluation(as_of=date(2024, 1, 10))
        outcomes = svc.get_outcomes(symbol="RELIANCE")
        assert len(outcomes) == 1
        assert outcomes[0].is_correct is False
        assert outcomes[0].actual_direction == "BEARISH"

    @patch("swing_scanner.services.evaluation.evaluation_service.fetch_close_price")
    def test_run_evaluation_skips_price_fetch_failure(self, mock_fetch, svc):
        pred = _pred(pred_date=date(2024, 1, 1), model_ver="v_fail")
        svc.store_prediction(pred)

        mock_fetch.side_effect = PriceFetchError("RELIANCE", "2024-01-01", "timeout")
        summary = svc.run_evaluation(as_of=date(2024, 1, 10))

        assert summary.skipped_count == 1
        assert summary.evaluated_count == 0

    @patch("swing_scanner.services.evaluation.evaluation_service.fetch_close_price")
    def test_run_evaluation_returns_summary(self, mock_fetch, svc):
        pred = _pred(pred_date=date(2024, 1, 1), model_ver="v_sum")
        svc.store_prediction(pred)
        mock_fetch.side_effect = [2000.0, 2050.0]

        summary = svc.run_evaluation(as_of=date(2024, 1, 10))
        assert isinstance(summary, EvaluationSummary)
        assert summary.evaluation_date == date(2024, 1, 10)

    @patch("swing_scanner.services.evaluation.evaluation_service.fetch_close_price")
    def test_get_rolling_metrics_after_evaluation(self, mock_fetch, svc):
        records = [
            _pred(symbol="RELIANCE", pred_date=date(2024, 1, i), model_ver=f"v{i}")
            for i in range(1, 6)
        ]
        svc.store_predictions(records)

        # 4 correct, 1 wrong
        mock_fetch.side_effect = (
            [2000.0, 2050.0] * 4 + [2000.0, 1950.0]
        )
        svc.run_evaluation(as_of=date(2024, 2, 1))

        metrics = svc.get_rolling_metrics(window_days=30)
        assert len(metrics) > 0
        agg = next((m for m in metrics if m.symbol is None), None)
        assert agg is not None
        assert abs(agg.accuracy - 0.80) < 0.01

    def test_future_predictions_counted_as_pending(self, svc):
        future_pred = _pred(
            pred_date=date(2099, 12, 1),
            model_ver="future",
        )
        svc.store_prediction(future_pred)
        summary = svc.run_evaluation(as_of=date.today())
        assert summary.pending_count >= 1

    @patch("swing_scanner.services.evaluation.evaluation_service.fetch_close_price")
    def test_high_confidence_accuracy(self, mock_fetch, svc):
        # 3 High-confidence correct, 1 wrong
        records = [
            _pred(symbol="RELIANCE", pred_date=date(2024, 1, i),
                  model_ver=f"hc{i}", conf="High", conf_score=0.80)
            for i in range(1, 5)
        ]
        svc.store_predictions(records)
        mock_fetch.side_effect = (
            [2000.0, 2050.0] * 3 + [2000.0, 1950.0]
        )
        svc.run_evaluation(as_of=date(2024, 2, 1))

        hca = svc.get_high_confidence_accuracy(window_days=30)
        assert hca is not None
        assert abs(hca - 0.75) < 0.01


# ─────────────────────────────────────────────────────────────────────────────
# EvaluationConfig tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEvaluationConfig:
    def test_defaults(self):
        cfg = EvaluationConfig()
        assert cfg.horizon_days == 3
        assert 30 in cfg.metric_windows

    def test_custom_db_path(self, tmp_path):
        cfg = EvaluationConfig(db_path=tmp_path / "custom.db")
        db  = DatabaseManager(cfg)
        assert (tmp_path / "custom.db").exists()


# ─────────────────────────────────────────────────────────────────────────────
# Data model tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDataModels:
    def test_rolling_metrics_str(self):
        m = RollingMetrics(
            snapshot_date=date.today(), symbol="RELIANCE", window_days=30,
            total_evaluated=10, correct=7, accuracy=0.7,
            precision_score=0.72, recall_score=0.68,
            high_conf_total=5, high_conf_correct=4, high_conf_accuracy=0.8,
        )
        s = str(m)
        assert "RELIANCE" in s
        assert "30d" in s

    def test_evaluation_summary_str(self):
        s = EvaluationSummary(
            evaluation_date=date.today(),
            pending_count=5, evaluated_count=3, skipped_count=1,
        )
        assert "evaluated=3" in str(s)
