"""
services/evaluation/evaluation_service.py
==========================================
EvaluationService — orchestrates the full prediction → outcome → metrics pipeline.

Responsibilities
----------------
1. **Store predictions** produced by Layer 4 + Scoring Engine into SQLite.
2. **Run evaluation** for any predictions whose horizon has elapsed:
     - Fetch the actual closing price on evaluation_date via yfinance
     - Compute actual direction (UP = BULLISH, DOWN = BEARISH)
     - Compare with predicted direction → is_correct flag
     - Persist ``OutcomeRecord``
3. **Compute and persist metrics**:
     - Rolling 30-day accuracy, precision, recall
     - High-confidence subset accuracy
     - Per-symbol and aggregate views
4. Return a rich ``EvaluationSummary`` after each run.

Usage::

    from swing_scanner.services.evaluation import EvaluationService
    from swing_scanner.core.evaluation_models import PredictionRecord
    from datetime import date

    svc = EvaluationService()

    # After daily prediction run — store today's predictions
    svc.store_prediction(prediction_record)

    # Run nightly / on-demand — evaluates any predictions that are due
    summary = svc.run_evaluation()
    print(summary)

    # Query metrics
    metrics = svc.get_rolling_metrics(window_days=30)
    for m in metrics:
        print(m)
"""

from __future__ import annotations

import logging
from datetime import date
from typing import List, Optional

from swing_scanner.config.evaluation_config import EvaluationConfig
from swing_scanner.core.evaluation_exceptions import (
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
from swing_scanner.services.evaluation.price_fetcher import fetch_close_price

logger = logging.getLogger(__name__)


class EvaluationService:
    """End-to-end prediction evaluation and metrics service.

    Parameters
    ----------
    config:
        ``EvaluationConfig`` instance.  Defaults to ``EvaluationConfig()``.
    db_manager:
        Optional pre-constructed ``DatabaseManager``.  If not supplied,
        one is created from *config*.  Inject a custom instance for testing.
    """

    def __init__(
        self,
        config: Optional[EvaluationConfig] = None,
        db_manager: Optional[DatabaseManager] = None,
    ) -> None:
        self._cfg = config or EvaluationConfig()
        self._db  = db_manager or DatabaseManager(self._cfg)
        logger.info(
            "EvaluationService initialised (db=%s, horizon=%dd)",
            self._cfg.db_path, self._cfg.horizon_days,
        )

    # ── Public API — storing predictions ──────────────────────────────────

    def store_prediction(self, record: PredictionRecord) -> Optional[int]:
        """Persist a single prediction.

        Duplicates (same symbol + date + model version) are silently skipped.

        Returns
        -------
        int | None
            The new row id, or ``None`` if a duplicate was skipped.
        """
        try:
            new_id = self._db.save_prediction(record)
            logger.info(
                "Stored prediction id=%d: %s %s on %s",
                new_id, record.symbol, record.predicted_direction,
                record.prediction_date,
            )
            return new_id
        except DuplicatePredictionError as exc:
            logger.debug("Duplicate skipped: %s", exc)
            return None

    def store_predictions(
        self, records: List[PredictionRecord]
    ) -> List[int]:
        """Persist multiple predictions, silently skipping duplicates."""
        return self._db.save_predictions_bulk(records)

    # ── Public API — running evaluation ───────────────────────────────────

    def run_evaluation(self, as_of: Optional[date] = None) -> EvaluationSummary:
        """Evaluate all predictions whose horizon has elapsed.

        For each pending prediction:
          1. Fetch ``price_at_prediction`` (close on prediction_date).
          2. Fetch ``price_at_evaluation`` (close on evaluation_date).
          3. Derive actual_direction from the price change.
          4. Compare with predicted_direction → is_correct.
          5. Persist outcome and update metrics snapshot.

        Parameters
        ----------
        as_of:
            Reference date.  Predictions with ``evaluation_date <= as_of``
            are processed.  Defaults to today.

        Returns
        -------
        EvaluationSummary
        """
        ref_date = as_of or date.today()
        logger.info("=== EvaluationService.run_evaluation as_of=%s ===", ref_date)

        pending  = self._db.get_pending_evaluations(as_of=ref_date)
        pending_future = self._db.count_pending(as_of=ref_date)

        evaluated_count = 0
        skipped_count   = 0

        for pred in pending:
            try:
                outcome = self._evaluate_single(pred)
                self._db.save_outcome(outcome)
                evaluated_count += 1
                logger.info(
                    "Evaluated %s %s → actual=%s  correct=%s",
                    pred.symbol, pred.prediction_date,
                    outcome.actual_direction,
                    "✓" if outcome.is_correct else "✗",
                )
            except OutcomeAlreadyRecordedError:
                logger.debug("Outcome already recorded for prediction_id=%d", pred.id)
            except PriceFetchError as exc:
                skipped_count += 1
                logger.warning("Price fetch failed — skipping: %s", exc)
            except Exception as exc:  # noqa: BLE001
                skipped_count += 1
                logger.error(
                    "Unexpected error evaluating prediction_id=%s: %s", pred.id, exc
                )

        # Compute and persist metrics snapshots
        rolling = self._compute_and_save_metrics(ref_date)

        summary = EvaluationSummary(
            evaluation_date  = ref_date,
            pending_count    = pending_future,
            evaluated_count  = evaluated_count,
            skipped_count    = skipped_count,
            rolling_metrics  = rolling,
        )
        logger.info("=== %s ===", summary)
        return summary

    # ── Public API — querying metrics ──────────────────────────────────────

    def get_rolling_metrics(
        self,
        window_days: int = 30,
        as_of: Optional[date] = None,
    ) -> List[RollingMetrics]:
        """Return rolling metrics for all symbols + an aggregate.

        Parameters
        ----------
        window_days:
            Look-back window in calendar days.
        as_of:
            Reference date.  Defaults to today.

        Returns
        -------
        list of RollingMetrics
            One entry per symbol that has outcomes, plus one aggregate entry
            (``symbol=None``) at the end.
        """
        ref = as_of or date.today()
        results: List[RollingMetrics] = []

        for sym in self._db.get_all_symbols():
            m = self._db.compute_rolling_metrics(
                window_days=window_days, symbol=sym, as_of=ref
            )
            if m:
                results.append(m)

        # Aggregate across all symbols
        agg = self._db.compute_rolling_metrics(
            window_days=window_days, symbol=None, as_of=ref
        )
        if agg:
            results.append(agg)

        return results

    def get_high_confidence_accuracy(
        self,
        window_days: int = 30,
        as_of: Optional[date] = None,
    ) -> Optional[float]:
        """Return rolling accuracy restricted to High-confidence predictions."""
        ref = as_of or date.today()
        m = self._db.compute_rolling_metrics(
            window_days=window_days, as_of=ref
        )
        return m.high_conf_accuracy if m else None

    def get_outcomes(
        self,
        symbol: Optional[str] = None,
        from_date: Optional[date] = None,
        to_date: Optional[date] = None,
    ) -> list:
        """Retrieve outcome records with optional filters."""
        return self._db.get_outcomes(
            symbol=symbol, from_date=from_date, to_date=to_date
        )

    # ── Internal helpers ───────────────────────────────────────────────────

    def _evaluate_single(self, pred: PredictionRecord) -> OutcomeRecord:
        """Fetch prices and build an OutcomeRecord for *pred*."""
        price_entry = fetch_close_price(pred.symbol, pred.prediction_date)
        price_exit  = fetch_close_price(pred.symbol, pred.evaluation_date)

        price_change_pct = (price_exit - price_entry) / price_entry * 100.0

        actual_direction = (
            "BULLISH"
            if price_exit > price_entry
            else "BEARISH"
        )

        is_correct = (pred.predicted_direction == actual_direction)

        return OutcomeRecord(
            id                  = None,
            prediction_id       = pred.id,
            symbol              = pred.symbol,
            prediction_date     = pred.prediction_date,
            evaluation_date     = pred.evaluation_date,
            predicted_direction = pred.predicted_direction,
            actual_direction    = actual_direction,
            price_at_prediction = round(price_entry, 4),
            price_at_evaluation = round(price_exit, 4),
            price_change_pct    = round(price_change_pct, 4),
            is_correct          = is_correct,
            confidence_level    = pred.confidence_level,
            confidence_score    = pred.confidence_score,
            risk_score          = pred.risk_score,
        )

    def _compute_and_save_metrics(
        self, ref_date: date
    ) -> List[RollingMetrics]:
        """Compute metrics for all configured windows and persist snapshots."""
        results: List[RollingMetrics] = []
        for window in self._cfg.metric_windows:
            for sym in [None] + self._db.get_all_symbols():
                m = self._db.compute_rolling_metrics(
                    window_days=window, symbol=sym, as_of=ref_date
                )
                if m:
                    try:
                        self._db.save_metrics_snapshot(m)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Could not save metrics snapshot: %s", exc)
                    if window == self._cfg.metric_windows[0]:
                        results.append(m)
        return results
