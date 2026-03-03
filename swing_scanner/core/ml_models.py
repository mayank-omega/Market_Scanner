"""Pydantic-style dataclasses for ML layer results."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


@dataclass
class EvaluationMetrics:
    """Hold evaluation metrics from a walk-forward validation run."""

    accuracy: float
    precision: float
    recall: float
    roc_auc: float
    n_samples: int
    n_folds: int

    def __str__(self) -> str:
        return (
            f"EvaluationMetrics(accuracy={self.accuracy:.4f}, "
            f"precision={self.precision:.4f}, recall={self.recall:.4f}, "
            f"roc_auc={self.roc_auc:.4f}, n_samples={self.n_samples}, "
            f"n_folds={self.n_folds})"
        )


@dataclass
class FeatureImportance:
    """Feature importance for a trained model."""

    symbol: str
    importances: Dict[str, float]  # feature_name -> importance score

    def top_n(self, n: int = 10) -> Dict[str, float]:
        """Return the top-N most important features."""
        return dict(
            sorted(self.importances.items(), key=lambda x: x[1], reverse=True)[:n]
        )


@dataclass
class TrainingResult:
    """Result returned by ModelTrainer.train()."""

    symbol: str
    model_version: str
    model_path: str
    metrics: EvaluationMetrics
    feature_importance: FeatureImportance
    trained_at: datetime = field(default_factory=datetime.utcnow)
    feature_names: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"TrainingResult(symbol={self.symbol}, version={self.model_version}, "
            f"metrics={self.metrics})"
        )


@dataclass
class SwingPrediction:
    """A single-symbol swing prediction."""

    symbol: str
    bullish_probability: float
    bearish_probability: float
    predicted_direction: str          # "BULLISH" | "BEARISH"
    confidence: float                 # max(bull_prob, bear_prob)
    model_version: str
    predicted_at: datetime = field(default_factory=datetime.utcnow)

    def __str__(self) -> str:
        return (
            f"SwingPrediction(symbol={self.symbol}, "
            f"direction={self.predicted_direction}, "
            f"confidence={self.confidence:.2%})"
        )


@dataclass
class PredictionBatch:
    """Batch of predictions across multiple symbols."""

    predictions: List[SwingPrediction]
    predicted_at: datetime = field(default_factory=datetime.utcnow)

    def bullish_symbols(self) -> List[str]:
        return [p.symbol for p in self.predictions if p.predicted_direction == "BULLISH"]

    def bearish_symbols(self) -> List[str]:
        return [p.symbol for p in self.predictions if p.predicted_direction == "BEARISH"]

    def top_bullish(self, n: int = 5) -> List[SwingPrediction]:
        return sorted(
            [p for p in self.predictions if p.predicted_direction == "BULLISH"],
            key=lambda x: x.bullish_probability,
            reverse=True,
        )[:n]

    def top_bearish(self, n: int = 5) -> List[SwingPrediction]:
        return sorted(
            [p for p in self.predictions if p.predicted_direction == "BEARISH"],
            key=lambda x: x.bearish_probability,
            reverse=True,
        )[:n]
