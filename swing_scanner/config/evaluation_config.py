"""
config/evaluation_config.py
============================
Configuration for the Evaluation Engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class EvaluationConfig:
    """All tunable parameters for the Evaluation Engine.

    Attributes
    ----------
    db_path:
        Path to the SQLite database file.
    horizon_days:
        Number of calendar days after the prediction date at which
        the outcome is evaluated.  Must match the ML model's forward_days.
    metric_windows:
        List of rolling window sizes (in calendar days) for which
        metrics snapshots are computed and persisted after each evaluation run.
    high_confidence_threshold:
        Minimum confidence_score to be considered a "high confidence" prediction
        for the high_conf_accuracy metric.
    """

    db_path:                  Path  = Path("data/evaluation.db")
    horizon_days:             int   = 3
    metric_windows:           List[int] = field(default_factory=lambda: [7, 30, 90])
    high_confidence_threshold: float = 0.65
