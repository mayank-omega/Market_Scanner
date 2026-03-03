"""
services/scoring/__init__.py
============================
Public surface for the Confidence & Risk Scoring Engine.

    from swing_scanner.services.scoring import ConfidenceEngine, SignalInput, ScoringResult
"""

from swing_scanner.services.scoring.confidence_engine import (
    ConfidenceEngine,
    ConfidenceLevel,
    ScoringResult,
    SignalDirection,
    SignalInput,
)

__all__ = [
    "ConfidenceEngine",
    "ConfidenceLevel",
    "ScoringResult",
    "SignalDirection",
    "SignalInput",
]
