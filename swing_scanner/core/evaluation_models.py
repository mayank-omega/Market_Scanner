"""
core/evaluation_models.py
==========================
Dataclasses for the Evaluation Engine — inputs, records, and metric results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import List, Optional


# ── Stored prediction record ──────────────────────────────────────────────────

@dataclass
class PredictionRecord:
    """A prediction as stored in the database."""
    id:                  Optional[int]
    prediction_date:     date
    symbol:              str
    predicted_direction: str          # BULLISH | BEARISH
    bullish_probability: float
    bearish_probability: float
    confidence_level:    str          # Low | Medium | High
    confidence_score:    float
    risk_score:          int
    model_version:       str
    horizon_days:        int = 3
    evaluation_date:     Optional[date] = None
    created_at:          Optional[datetime] = None


# ── Outcome record (filled after horizon ends) ────────────────────────────────

@dataclass
class OutcomeRecord:
    """The evaluated outcome for a prediction after the horizon has elapsed."""
    id:                  Optional[int]
    prediction_id:       int
    symbol:              str
    prediction_date:     date
    evaluation_date:     date
    predicted_direction: str
    actual_direction:    str
    price_at_prediction: float
    price_at_evaluation: float
    price_change_pct:    float
    is_correct:          bool
    confidence_level:    str
    confidence_score:    float
    risk_score:          int
    evaluated_at:        Optional[datetime] = None


# ── Metrics ───────────────────────────────────────────────────────────────────

@dataclass
class RollingMetrics:
    """Evaluation metrics over a rolling window for one symbol (or all)."""
    snapshot_date:      date
    symbol:             Optional[str]       # None = aggregate across all symbols
    window_days:        int

    total_evaluated:    int
    correct:            int
    accuracy:           float

    precision_score:    Optional[float]     # TP / (TP + FP), None if no positives
    recall_score:       Optional[float]     # TP / (TP + FN), None if no positives

    high_conf_total:    int
    high_conf_correct:  int
    high_conf_accuracy: Optional[float]     # None if no high-conf predictions

    def __str__(self) -> str:
        sym = self.symbol or "ALL"
        prec = f"{self.precision_score:.4f}" if self.precision_score is not None else "N/A"
        rec  = f"{self.recall_score:.4f}"    if self.recall_score    is not None else "N/A"
        hca  = f"{self.high_conf_accuracy:.4f}" if self.high_conf_accuracy is not None else "N/A"
        return (
            f"RollingMetrics({sym} | {self.window_days}d window | "
            f"n={self.total_evaluated} | acc={self.accuracy:.4f} | "
            f"prec={prec} | rec={rec} | high_conf_acc={hca})"
        )


@dataclass
class EvaluationSummary:
    """Full evaluation summary returned by EvaluationService.run_evaluation()."""
    evaluation_date:    date
    pending_count:      int             # predictions not yet due
    evaluated_count:    int             # outcomes recorded in this run
    skipped_count:      int             # due but price fetch failed
    rolling_metrics:    List[RollingMetrics] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"EvaluationSummary(date={self.evaluation_date} | "
            f"evaluated={self.evaluated_count} | "
            f"skipped={self.skipped_count} | "
            f"pending={self.pending_count})"
        )
