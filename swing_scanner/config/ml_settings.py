"""Configuration for Layer 4 – ML Prediction."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class MLConfig:
    """All hyper-parameters and paths for the ML layer.

    Designed to drop-in alongside the existing ``AppConfig`` / ``FeatureConfig``
    without breaking anything in Layers 1-3.
    """

    # ── Model storage ──────────────────────────────────────────────────────
    model_dir: Path = Path("models")
    """Root directory where per-symbol model artefacts are saved."""

    # ── Target engineering ─────────────────────────────────────────────────
    forward_days: int = 3
    """Number of calendar days forward to compute the price direction label."""

    price_col_suffix: str = "_close"
    """Suffix used to identify the close-price column for each symbol,
    e.g. ``reliance_close``."""

    # ── Walk-forward CV ────────────────────────────────────────────────────
    n_splits: int = 5
    """Number of ``TimeSeriesSplit`` folds."""

    min_train_size: Optional[int] = None
    """If set, the first training fold is at least this many rows."""

    # ── XGBoost hyper-parameters ───────────────────────────────────────────
    xgb_params: Dict[str, Any] = field(
        default_factory=lambda: {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": -1,
            "use_label_encoder": False,
            "verbosity": 0,
        }
    )

    # ── LightGBM hyper-parameters ──────────────────────────────────────────
    lgbm_params: Dict[str, Any] = field(
        default_factory=lambda: {
            "objective": "binary",
            "metric": "binary_logloss",
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": -1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_samples": 10,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
    )

    # ── Model choice ───────────────────────────────────────────────────────
    model_backend: str = "xgboost"
    """Either ``"xgboost"`` or ``"lightgbm"``."""

    # ── Minimum data requirements ──────────────────────────────────────────
    min_rows_for_training: int = 120
    """Reject training if fewer than this many labelled rows are available."""

    min_rows_for_prediction: int = 1
    """Reject prediction if the input has fewer rows than this."""

    # ── Feature selection ──────────────────────────────────────────────────
    drop_cols: tuple = (
        "date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adj_close",
    )
    """Column name fragments to drop before training/predicting."""
