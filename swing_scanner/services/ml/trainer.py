"""ModelTrainer – trains per-symbol swing prediction models.

Design decisions
----------------
* **No data leakage** – uses ``sklearn.model_selection.TimeSeriesSplit``; the
  test fold is always strictly after the training fold in time.
* **Walk-forward CV** – evaluation metrics are averaged across all folds.
* **Per-symbol models** – each symbol gets its own serialised artefact on disk.
* **Model versioning** – each saved model embeds a UTC ISO-8601 timestamp in
  its filename so old versions are never silently overwritten.
* **Backend agnostic** – supports both XGBoost and LightGBM via ``MLConfig``.
"""
from __future__ import annotations

import json
import logging
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit

from swing_scanner.config.ml_settings import MLConfig
from swing_scanner.core.ml_exceptions import (
    FeatureValidationError,
    InsufficientDataError,
    ModelTrainingError,
)
from swing_scanner.core.ml_models import (
    EvaluationMetrics,
    FeatureImportance,
    TrainingResult,
)
from swing_scanner.services.ml.utils import (
    build_target,
    extract_feature_columns,
    sanitise_symbol,
)

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Train and persist a swing-direction classifier for a single NSE symbol.

    Parameters
    ----------
    config:
        ``MLConfig`` instance controlling all hyper-parameters and paths.

    Example
    -------
    >>> from swing_scanner.config.ml_settings import MLConfig
    >>> from swing_scanner.services.ml.trainer import ModelTrainer
    >>> trainer = ModelTrainer(MLConfig())
    >>> result = trainer.train(feature_df, symbol="reliance")
    >>> print(result)
    """

    def __init__(self, config: Optional[MLConfig] = None) -> None:
        self.config = config or MLConfig()
        self._model_dir = Path(self.config.model_dir)
        self._model_dir.mkdir(parents=True, exist_ok=True)

    # ── Public API ─────────────────────────────────────────────────────────

    def train(self, feature_df: pd.DataFrame, symbol: str) -> TrainingResult:
        """Train a model for *symbol* and save it to disk.

        Parameters
        ----------
        feature_df:
            The unified DataFrame returned by ``FeatureBuilder.build()``.
        symbol:
            NSE ticker (e.g. ``"RELIANCE"`` or ``"reliance"``).  The method
            resolves the correct column prefix automatically.

        Returns
        -------
        TrainingResult
            Includes evaluation metrics, feature importances, model path, and
            version tag.

        Raises
        ------
        FeatureValidationError
            If required columns are missing from *feature_df*.
        InsufficientDataError
            If there are not enough labelled rows to train.
        ModelTrainingError
            If the underlying estimator raises an unexpected error.
        """
        clean_symbol = sanitise_symbol(symbol)
        logger.info("Starting training for symbol=%s", clean_symbol)

        # 1. Validate and prepare data
        X, y = self._prepare_data(feature_df, clean_symbol)

        # 2. Walk-forward cross-validation
        metrics = self._walk_forward_cv(X, y)

        # 3. Final model – retrain on full dataset
        model = self._build_estimator()
        try:
            model.fit(X, y)
        except Exception as exc:
            raise ModelTrainingError(
                f"Final model fit failed for {clean_symbol}: {exc}"
            ) from exc

        feature_names: List[str] = list(X.columns)
        importance = self._get_feature_importance(model, feature_names, clean_symbol)

        # 4. Persist
        version = self._make_version()
        model_path = self._save(model, clean_symbol, version, feature_names)

        result = TrainingResult(
            symbol=clean_symbol,
            model_version=version,
            model_path=str(model_path),
            metrics=metrics,
            feature_importance=importance,
            feature_names=feature_names,
        )
        logger.info("Training complete for symbol=%s → %s", clean_symbol, result)
        return result

    def train_all(
        self, feature_df: pd.DataFrame, symbols: List[str]
    ) -> Dict[str, TrainingResult]:
        """Convenience wrapper – train models for multiple symbols.

        Symbols that fail training are logged and skipped; the method never
        raises an exception for individual failures.

        Parameters
        ----------
        feature_df:
            Unified feature DataFrame.
        symbols:
            List of NSE tickers to train.

        Returns
        -------
        dict
            Mapping ``symbol → TrainingResult`` for successfully trained
            symbols.
        """
        results: Dict[str, TrainingResult] = {}
        for sym in symbols:
            try:
                results[sanitise_symbol(sym)] = self.train(feature_df, sym)
            except (InsufficientDataError, FeatureValidationError) as exc:
                logger.warning("Skipping %s – data issue: %s", sym, exc)
            except ModelTrainingError as exc:
                logger.error("Training failed for %s: %s", sym, exc)
        return results

    # ── Internal helpers ───────────────────────────────────────────────────

    def _prepare_data(
        self, df: pd.DataFrame, symbol: str
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Build ``(X, y)`` from the unified feature DataFrame."""
        close_col = self._find_close_col(df, symbol)
        feature_cols = extract_feature_columns(df, symbol, self.config.drop_cols)

        if not feature_cols:
            raise FeatureValidationError(
                f"No feature columns found for symbol='{symbol}' in DataFrame. "
                f"Available columns: {list(df.columns[:20])}"
            )

        target = build_target(df, close_col, self.config.forward_days)
        valid_mask = target.notna()

        X = df.loc[valid_mask, feature_cols].copy()
        y = target.loc[valid_mask].astype(int)

        # Drop rows with any NaN in features
        nan_mask = X.notna().all(axis=1)
        X = X.loc[nan_mask]
        y = y.loc[nan_mask]

        if len(X) < self.config.min_rows_for_training:
            raise InsufficientDataError(
                f"Only {len(X)} labelled rows available for symbol='{symbol}'; "
                f"need at least {self.config.min_rows_for_training}."
            )

        logger.debug(
            "symbol=%s  X.shape=%s  class_balance=%.2f%%",
            symbol,
            X.shape,
            y.mean() * 100,
        )
        return X, y

    def _find_close_col(self, df: pd.DataFrame, symbol: str) -> str:
        """Locate the close-price column for *symbol* in *df*."""
        candidates = [
            f"{symbol}{self.config.price_col_suffix}",
            f"{symbol}_close",
            f"{symbol}_adj_close",
            f"{symbol}_adjclose",
        ]
        for col in candidates:
            if col in df.columns:
                return col
            # Case-insensitive fallback
            matches = [c for c in df.columns if c.lower() == col.lower()]
            if matches:
                return matches[0]

        raise FeatureValidationError(
            f"Cannot find close-price column for symbol='{symbol}'. "
            f"Tried: {candidates}.  Available: {list(df.columns[:30])}"
        )

    def _walk_forward_cv(self, X: pd.DataFrame, y: pd.Series) -> EvaluationMetrics:
        """Run TimeSeriesSplit CV and return averaged metrics."""
        tscv = TimeSeriesSplit(
            n_splits=self.config.n_splits,
            min_samples_leaf=self.config.min_train_size,
        ) if self.config.min_train_size else TimeSeriesSplit(n_splits=self.config.n_splits)

        fold_metrics: List[Dict[str, float]] = []

        for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            if len(np.unique(y_train)) < 2:
                logger.warning("Fold %d skipped – only one class in training set.", fold_idx)
                continue

            model = self._build_estimator()
            try:
                model.fit(X_train, y_train)
            except Exception as exc:
                logger.warning("Fold %d failed: %s", fold_idx, exc)
                continue

            proba = model.predict_proba(X_test)[:, 1]
            preds = (proba >= 0.5).astype(int)

            fold_metrics.append(
                {
                    "accuracy": accuracy_score(y_test, preds),
                    "precision": precision_score(y_test, preds, zero_division=0),
                    "recall": recall_score(y_test, preds, zero_division=0),
                    "roc_auc": roc_auc_score(y_test, proba)
                    if len(np.unique(y_test)) > 1
                    else float("nan"),
                }
            )
            logger.debug(
                "Fold %d: accuracy=%.4f  roc_auc=%.4f",
                fold_idx,
                fold_metrics[-1]["accuracy"],
                fold_metrics[-1]["roc_auc"],
            )

        if not fold_metrics:
            raise ModelTrainingError("All CV folds failed – cannot compute metrics.")

        def _mean(key: str) -> float:
            vals = [m[key] for m in fold_metrics if not np.isnan(m[key])]
            return float(np.mean(vals)) if vals else float("nan")

        return EvaluationMetrics(
            accuracy=_mean("accuracy"),
            precision=_mean("precision"),
            recall=_mean("recall"),
            roc_auc=_mean("roc_auc"),
            n_samples=len(X),
            n_folds=len(fold_metrics),
        )

    def _build_estimator(self) -> Any:
        """Instantiate a fresh estimator according to ``config.model_backend``."""
        backend = self.config.model_backend.lower()
        if backend == "xgboost":
            try:
                from xgboost import XGBClassifier
                return XGBClassifier(**self.config.xgb_params)
            except ImportError as exc:
                raise ModelTrainingError(
                    "xgboost is not installed. Run: pip install xgboost"
                ) from exc
        elif backend == "lightgbm":
            try:
                from lightgbm import LGBMClassifier
                return LGBMClassifier(**self.config.lgbm_params)
            except ImportError as exc:
                raise ModelTrainingError(
                    "lightgbm is not installed. Run: pip install lightgbm"
                ) from exc
        else:
            raise ModelTrainingError(
                f"Unknown model_backend='{backend}'. Choose 'xgboost' or 'lightgbm'."
            )

    @staticmethod
    def _get_feature_importance(
        model: Any, feature_names: List[str], symbol: str
    ) -> FeatureImportance:
        """Extract normalised feature importances from the fitted model."""
        try:
            raw: np.ndarray = model.feature_importances_
            total = raw.sum() or 1.0
            importances = {
                name: float(score / total)
                for name, score in zip(feature_names, raw)
            }
        except AttributeError:
            importances = {}
        return FeatureImportance(symbol=symbol, importances=importances)

    # ── Persistence ────────────────────────────────────────────────────────

    @staticmethod
    def _make_version() -> str:
        """Return a UTC timestamp string used as a model version tag."""
        return datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    def _save(
        self,
        model: Any,
        symbol: str,
        version: str,
        feature_names: List[str],
    ) -> Path:
        """Serialise the model + metadata to disk.

        Artefacts
        ---------
        ``{model_dir}/{symbol}/{version}.pkl``   – pickled estimator
        ``{model_dir}/{symbol}/{version}.json``  – metadata (version, features)
        ``{model_dir}/{symbol}/latest.txt``      – pointer to latest version
        """
        symbol_dir = self._model_dir / symbol
        symbol_dir.mkdir(parents=True, exist_ok=True)

        model_path = symbol_dir / f"{version}.pkl"
        meta_path = symbol_dir / f"{version}.json"
        latest_path = symbol_dir / "latest.txt"

        with open(model_path, "wb") as fh:
            pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)

        metadata = {
            "symbol": symbol,
            "version": version,
            "backend": self.config.model_backend,
            "forward_days": self.config.forward_days,
            "feature_names": feature_names,
            "trained_at": datetime.now(tz=timezone.utc).isoformat(),
        }
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)

        latest_path.write_text(version, encoding="utf-8")

        logger.info("Model saved → %s", model_path)
        return model_path
