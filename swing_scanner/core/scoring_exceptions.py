"""
core/scoring_exceptions.py
===========================
Exceptions for the Confidence & Risk Scoring Engine.
"""

from __future__ import annotations

from typing import List


class ScoringError(Exception):
    """Base exception for the scoring layer."""


class ScoringValidationError(ScoringError):
    """Raised when a ``SignalInput`` fails validation."""

    def __init__(self, symbol: str, errors: List[str]) -> None:
        self.symbol = symbol
        self.errors = errors
        msg = f"Validation failed for '{symbol}': " + "; ".join(errors)
        super().__init__(msg)
