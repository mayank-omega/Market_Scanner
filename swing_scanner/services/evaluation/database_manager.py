"""
services/evaluation/database_manager.py
========================================
DatabaseManager — all SQLite read/write operations for the Evaluation Engine.

Design notes
------------
* Single-file SQLite database; path comes from ``EvaluationConfig``.
* All public methods are atomic — they open, execute, and close within
  a single ``with conn:`` context (auto-commit on success, rollback on error).
* ``executemany`` is used for bulk inserts to minimise round-trips.
* No ORM — raw parameterised SQL keeps the dependency footprint minimal
  and makes query plans easy to reason about.
* Thread-safe: ``check_same_thread=False`` with ``WAL`` journal mode so
  the FastAPI layer can call from async workers safely.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Generator, List, Optional

from swing_scanner.config.evaluation_config import EvaluationConfig
from swing_scanner.core.evaluation_exceptions import (
    DatabaseError,
    DuplicatePredictionError,
    OutcomeAlreadyRecordedError,
)
from swing_scanner.core.evaluation_models import (
    OutcomeRecord,
    PredictionRecord,
    RollingMetrics,
)
from swing_scanner.services.evaluation.schema import ALL_DDL, SCHEMA_VERSION
from swing_scanner.utils.logger import get_logger

logger = get_logger(__name__)


class DatabaseManager:
    """Manages all persistence for the Evaluation Engine.

    Parameters
    ----------
    config:
        ``EvaluationConfig`` instance controlling the DB path and settings.
    """

    def __init__(self, config: Optional[EvaluationConfig] = None) -> None:
        self._cfg = config or EvaluationConfig()
        self._db_path = Path(self._cfg.db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    # ── Context manager ────────────────────────────────────────────────────

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        """Yield a configured connection; auto-commit or rollback."""
        conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
            detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise DatabaseError(f"SQLite error: {exc}") from exc
        finally:
            conn.close()

    # ── Schema initialisation ──────────────────────────────────────────────

    def _initialise(self) -> None:
        """Create tables and indices if they don't exist, record schema version."""
        try:
            with self._connect() as conn:
                for ddl in ALL_DDL:
                    conn.execute(ddl)
                # Record schema version if not already present
                row = conn.execute(
                    "SELECT version FROM schema_version ORDER BY rowid DESC LIMIT 1"
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO schema_version (version) VALUES (?)",
                        (SCHEMA_VERSION,),
                    )
            logger.debug("Database initialised at %s", self._db_path)
        except DatabaseError as exc:
            logger.error("Failed to initialise database: %s", exc)
            raise

    # ── Prediction CRUD ────────────────────────────────────────────────────

    def save_prediction(self, record: PredictionRecord) -> int:
        """Persist a new prediction.

        Returns
        -------
        int
            The auto-generated ``id`` of the inserted row.

        Raises
        ------
        DuplicatePredictionError
            If a prediction for the same symbol + prediction_date already exists.
        """
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM predictions "
                "WHERE symbol = ? AND prediction_date = ? AND model_version = ?",
                (record.symbol,
                 _fmt_date(record.prediction_date),
                 record.model_version),
            ).fetchone()
            if existing:
                raise DuplicatePredictionError(
                    f"Prediction for {record.symbol} on "
                    f"{record.prediction_date} (model={record.model_version}) "
                    f"already exists (id={existing['id']})."
                )

            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    prediction_date, symbol, predicted_direction,
                    bullish_probability, bearish_probability,
                    confidence_level, confidence_score, risk_score,
                    model_version, horizon_days
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _fmt_date(record.prediction_date),
                    record.symbol,
                    record.predicted_direction,
                    record.bullish_probability,
                    record.bearish_probability,
                    record.confidence_level,
                    record.confidence_score,
                    record.risk_score,
                    record.model_version,
                    record.horizon_days,
                ),
            )
            new_id = cursor.lastrowid
            logger.debug("Saved prediction id=%d for %s", new_id, record.symbol)
            return new_id

    def save_predictions_bulk(
        self, records: List[PredictionRecord]
    ) -> List[int]:
        """Save multiple predictions, skipping duplicates gracefully."""
        ids: List[int] = []
        for rec in records:
            try:
                ids.append(self.save_prediction(rec))
            except DuplicatePredictionError as exc:
                logger.warning("Skipping duplicate: %s", exc)
        return ids

    def get_pending_evaluations(self, as_of: date) -> List[PredictionRecord]:
        """Return predictions whose evaluation_date <= *as_of* and have no outcome."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.*
                FROM   predictions p
                LEFT JOIN outcomes o ON o.prediction_id = p.id
                WHERE  o.id IS NULL
                AND    p.evaluation_date <= ?
                ORDER  BY p.evaluation_date, p.symbol
                """,
                (_fmt_date(as_of),),
            ).fetchall()
        return [_row_to_prediction(r) for r in rows]

    def get_prediction_by_id(self, prediction_id: int) -> Optional[PredictionRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
            ).fetchone()
        return _row_to_prediction(row) if row else None

    def get_predictions_for_symbol(
        self,
        symbol: str,
        from_date: Optional[date] = None,
        to_date: Optional[date] = None,
    ) -> List[PredictionRecord]:
        query = "SELECT * FROM predictions WHERE symbol = ?"
        params: list = [symbol]
        if from_date:
            query += " AND prediction_date >= ?"
            params.append(_fmt_date(from_date))
        if to_date:
            query += " AND prediction_date <= ?"
            params.append(_fmt_date(to_date))
        query += " ORDER BY prediction_date"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [_row_to_prediction(r) for r in rows]

    # ── Outcome CRUD ───────────────────────────────────────────────────────

    def save_outcome(self, record: OutcomeRecord) -> int:
        """Persist an evaluation outcome.

        Raises
        ------
        OutcomeAlreadyRecordedError
            If an outcome for this prediction_id already exists.
        """
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM outcomes WHERE prediction_id = ?",
                (record.prediction_id,),
            ).fetchone()
            if existing:
                raise OutcomeAlreadyRecordedError(
                    f"Outcome for prediction_id={record.prediction_id} already recorded."
                )
            cursor = conn.execute(
                """
                INSERT INTO outcomes (
                    prediction_id, symbol, prediction_date, evaluation_date,
                    predicted_direction, actual_direction,
                    price_at_prediction, price_at_evaluation, price_change_pct,
                    is_correct, confidence_level, confidence_score, risk_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.prediction_id,
                    record.symbol,
                    _fmt_date(record.prediction_date),
                    _fmt_date(record.evaluation_date),
                    record.predicted_direction,
                    record.actual_direction,
                    record.price_at_prediction,
                    record.price_at_evaluation,
                    record.price_change_pct,
                    int(record.is_correct),
                    record.confidence_level,
                    record.confidence_score,
                    record.risk_score,
                ),
            )
            new_id = cursor.lastrowid
            logger.debug(
                "Saved outcome id=%d for prediction_id=%d (%s)",
                new_id, record.prediction_id, record.symbol,
            )
            return new_id

    def get_outcomes(
        self,
        symbol: Optional[str] = None,
        from_date: Optional[date] = None,
        to_date: Optional[date] = None,
        confidence_level: Optional[str] = None,
    ) -> List[OutcomeRecord]:
        """Retrieve outcome records with optional filters."""
        query = "SELECT * FROM outcomes WHERE 1=1"
        params: list = []
        if symbol:
            query += " AND symbol = ?"
            params.append(symbol)
        if from_date:
            query += " AND evaluation_date >= ?"
            params.append(_fmt_date(from_date))
        if to_date:
            query += " AND evaluation_date <= ?"
            params.append(_fmt_date(to_date))
        if confidence_level:
            query += " AND confidence_level = ?"
            params.append(confidence_level)
        query += " ORDER BY evaluation_date, symbol"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [_row_to_outcome(r) for r in rows]

    # ── Metrics queries ────────────────────────────────────────────────────

    def compute_rolling_metrics(
        self,
        window_days: int = 30,
        symbol: Optional[str] = None,
        as_of: Optional[date] = None,
    ) -> Optional[RollingMetrics]:
        """Compute rolling metrics directly from the outcomes table.

        Parameters
        ----------
        window_days:
            Look-back window in calendar days.
        symbol:
            If provided, restrict to this symbol.  None = aggregate all.
        as_of:
            Reference date for the window end.  Defaults to today.
        """
        ref_date   = as_of or date.today()
        from_date  = date.fromordinal(ref_date.toordinal() - window_days)

        query = """
            SELECT
                COUNT(*)                                        AS total,
                SUM(is_correct)                                 AS correct,
                SUM(CASE WHEN predicted_direction = 'BULLISH'
                         THEN 1 ELSE 0 END)                     AS pred_pos,
                SUM(CASE WHEN predicted_direction = 'BULLISH'
                         AND is_correct = 1
                         THEN 1 ELSE 0 END)                     AS tp,
                SUM(CASE WHEN actual_direction = 'BULLISH'
                         THEN 1 ELSE 0 END)                     AS actual_pos,
                SUM(CASE WHEN confidence_level = 'High'
                         THEN 1 ELSE 0 END)                     AS hc_total,
                SUM(CASE WHEN confidence_level = 'High'
                         AND is_correct = 1
                         THEN 1 ELSE 0 END)                     AS hc_correct
            FROM outcomes
            WHERE evaluation_date >= ?
              AND evaluation_date <= ?
        """
        params: list = [_fmt_date(from_date), _fmt_date(ref_date)]
        if symbol:
            query += " AND symbol = ?"
            params.append(symbol)

        with self._connect() as conn:
            row = conn.execute(query, params).fetchone()

        if not row or row["total"] == 0:
            return None

        total       = row["total"]
        correct     = row["correct"] or 0
        pred_pos    = row["pred_pos"] or 0
        tp          = row["tp"] or 0
        actual_pos  = row["actual_pos"] or 0
        hc_total    = row["hc_total"] or 0
        hc_correct  = row["hc_correct"] or 0

        accuracy    = correct / total
        precision   = (tp / pred_pos)   if pred_pos  > 0 else None
        recall      = (tp / actual_pos) if actual_pos > 0 else None
        hc_accuracy = (hc_correct / hc_total) if hc_total > 0 else None

        return RollingMetrics(
            snapshot_date      = ref_date,
            symbol             = symbol,
            window_days        = window_days,
            total_evaluated    = total,
            correct            = correct,
            accuracy           = round(accuracy,  4),
            precision_score    = round(precision, 4) if precision is not None else None,
            recall_score       = round(recall,    4) if recall    is not None else None,
            high_conf_total    = hc_total,
            high_conf_correct  = hc_correct,
            high_conf_accuracy = round(hc_accuracy, 4) if hc_accuracy is not None else None,
        )

    def save_metrics_snapshot(self, metrics: RollingMetrics) -> int:
        """Persist a metrics snapshot for historical tracking."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO metrics_snapshots (
                    snapshot_date, symbol, window_days,
                    total_evaluated, correct, accuracy,
                    precision_score, recall_score,
                    high_conf_total, high_conf_correct, high_conf_accuracy
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _fmt_date(metrics.snapshot_date),
                    metrics.symbol,
                    metrics.window_days,
                    metrics.total_evaluated,
                    metrics.correct,
                    metrics.accuracy,
                    metrics.precision_score,
                    metrics.recall_score,
                    metrics.high_conf_total,
                    metrics.high_conf_correct,
                    metrics.high_conf_accuracy,
                ),
            )
            return cursor.lastrowid

    def count_pending(self, as_of: Optional[date] = None) -> int:
        """Count predictions that are not yet due for evaluation."""
        ref = as_of or date.today()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS n
                FROM   predictions p
                LEFT JOIN outcomes o ON o.prediction_id = p.id
                WHERE  o.id IS NULL
                AND    p.evaluation_date > ?
                """,
                (_fmt_date(ref),),
            ).fetchone()
        return row["n"] if row else 0

    def get_all_symbols(self) -> List[str]:
        """Return distinct symbols that have at least one prediction."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT symbol FROM predictions ORDER BY symbol"
            ).fetchall()
        return [r["symbol"] for r in rows]


# ── Private helpers ───────────────────────────────────────────────────────────

def _fmt_date(d: date) -> str:
    return d.isoformat() if isinstance(d, date) else str(d)


def _row_to_prediction(row: sqlite3.Row) -> PredictionRecord:
    return PredictionRecord(
        id                  = row["id"],
        prediction_date     = date.fromisoformat(row["prediction_date"]),
        symbol              = row["symbol"],
        predicted_direction = row["predicted_direction"],
        bullish_probability = row["bullish_probability"],
        bearish_probability = row["bearish_probability"],
        confidence_level    = row["confidence_level"],
        confidence_score    = row["confidence_score"],
        risk_score          = row["risk_score"],
        model_version       = row["model_version"],
        horizon_days        = row["horizon_days"],
        evaluation_date     = date.fromisoformat(row["evaluation_date"])
                              if row["evaluation_date"] else None,
        created_at          = datetime.fromisoformat(row["created_at"])
                              if row["created_at"] else None,
    )


def _row_to_outcome(row: sqlite3.Row) -> OutcomeRecord:
    return OutcomeRecord(
        id                  = row["id"],
        prediction_id       = row["prediction_id"],
        symbol              = row["symbol"],
        prediction_date     = date.fromisoformat(row["prediction_date"]),
        evaluation_date     = date.fromisoformat(row["evaluation_date"]),
        predicted_direction = row["predicted_direction"],
        actual_direction    = row["actual_direction"],
        price_at_prediction = row["price_at_prediction"],
        price_at_evaluation = row["price_at_evaluation"],
        price_change_pct    = row["price_change_pct"],
        is_correct          = bool(row["is_correct"]),
        confidence_level    = row["confidence_level"],
        confidence_score    = row["confidence_score"],
        risk_score          = row["risk_score"],
        evaluated_at        = datetime.fromisoformat(row["evaluated_at"])
                              if row["evaluated_at"] else None,
    )
