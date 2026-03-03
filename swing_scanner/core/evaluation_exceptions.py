"""
core/evaluation_exceptions.py
==============================
Typed exceptions for the Evaluation Engine.
"""

from __future__ import annotations


class EvaluationError(Exception):
    """Base exception for the evaluation layer."""


class DatabaseError(EvaluationError):
    """Raised on SQLite operation failures."""


class PriceFetchError(EvaluationError):
    """Raised when a historical price cannot be fetched for evaluation."""

    def __init__(self, symbol: str, eval_date: str, reason: str) -> None:
        self.symbol    = symbol
        self.eval_date = eval_date
        self.reason    = reason
        super().__init__(
            f"Cannot fetch price for {symbol} on {eval_date}: {reason}"
        )


class DuplicatePredictionError(EvaluationError):
    """Raised when attempting to store a prediction that already exists."""


class OutcomeAlreadyRecordedError(EvaluationError):
    """Raised when an outcome for a prediction_id already exists."""
