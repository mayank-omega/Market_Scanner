"""ModelPredictor – loads a trained model and produces swing predictions.

Design notes
------------
* Models are loaded lazily and cached in memory per symbol to avoid
  repeated disk I/O across multiple prediction calls.
* Version can be pinned (``version="20240101T120000Z"``) or left as
  ``None`` to auto-resolve the latest version from the ``latest.txt`` pointer.
* Prediction always uses the *last available row* for a given symbol after
  feature columns are resolved (most recent market observation).
"""
from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from swing_scanner.config.ml_settings import MLConfig
from swing_scanner.core.ml_exceptions import (
    FeatureValidationError,
    ModelNotFoundError,
    ModelPredictionError,
)
from swing_scanner.core.ml_models import PredictionBatch, SwingPrediction
from swing_scanner.services.ml.utils import (
    extract_feature_columns,
    sanitise_symbol,
)

logger = logging.getLogger(__name__)

# Cached artefact bundle (model + metadata) keyed by (symbol, version)
_MODEL_CACHE: Dict[tuple, "_ModelBundle"] = {}


class _ModelBundle:
    """Lightweight container for a loaded model and its metadata."""

    def __init__(self, model: object, metadata: dict) -> None:
        self.model = model
        self.metadata = metadata
        self.feature_names: List[str] = metadata.get("feature_names", [])
        self.version: str = metadata.get("version", "unknown")


class ModelPredictor:
    """Generate 3-day swing direction probabilities for NSE stocks.

    Parameters
    ----------
    config:
        ``MLConfig`` instance.  Must use the same ``model_dir`` that was used
        during training.

    Example
    -------
    >>> from swing_scanner.config.ml_settings import MLConfig
    >>> from swing_scanner.services.ml.predictor import ModelPredictor
    >>> predictor = ModelPredictor(MLConfig())
    >>> prediction = predictor.predict(feature_df, symbol="reliance")
    >>> print(prediction)
    >>> batch = predictor.predict_all(feature_df, symbols=["reliance", "tcs", "infy"])
    >>> for p in batch.top_bullish(3):
    ...     print(p)
    """

    def __init__(self, config: Optional[MLConfig] = None) -> None:
        self.config = config or MLConfig()
        self._model_dir = Path(self.config.model_dir)

    # ── Public API ─────────────────────────────────────────────────────────

    def predict(
        self,
        feature_df: pd.DataFrame,
        symbol: str,
        version: Optional[str] = None,
    ) -> SwingPrediction:
        """Predict the 3-day swing direction for a single *symbol*.

        Parameters
        ----------
        feature_df:
            The unified feature DataFrame (same contract as Layer 3 output).
        symbol:
            NSE ticker string.
        version:
            Specific model version to use.  Defaults to the latest saved version.

        Returns
        -------
        SwingPrediction
            Contains ``bullish_probability``, ``bearish_probability``,
            ``predicted_direction``, and ``confidence``.

        Raises
        ------
        ModelNotFoundError
            If no model artefact exists for *symbol*.
        FeatureValidationError
            If the required feature columns are absent from *feature_df*.
        ModelPredictionError
            If the model raises an unexpected error during inference.
        """
        clean_symbol = sanitise_symbol(symbol)
        bundle = self._load(clean_symbol, version)
        X = self._prepare_input(feature_df, clean_symbol, bundle)

        try:
            proba: np.ndarray = bundle.model.predict_proba(X)
        except Exception as exc:
            raise ModelPredictionError(
                f"Prediction failed for symbol='{clean_symbol}': {exc}"
            ) from exc

        bull_prob = float(proba[0, 1])
        bear_prob = float(proba[0, 0])
        direction = "BULLISH" if bull_prob >= 0.5 else "BEARISH"
        confidence = max(bull_prob, bear_prob)

        prediction = SwingPrediction(
            symbol=clean_symbol,
            bullish_probability=round(bull_prob, 6),
            bearish_probability=round(bear_prob, 6),
            predicted_direction=direction,
            confidence=round(confidence, 6),
            model_version=bundle.version,
        )
        logger.info("Predicted %s → %s", clean_symbol, prediction)
        return prediction

    def predict_all(
        self,
        feature_df: pd.DataFrame,
        symbols: List[str],
        version: Optional[str] = None,
    ) -> PredictionBatch:
        """Run predictions for multiple symbols and return a ``PredictionBatch``.

        Symbols that fail prediction are logged and skipped.

        Parameters
        ----------
        feature_df:
            Unified feature DataFrame.
        symbols:
            List of NSE tickers.
        version:
            Optionally pin every symbol to this model version.

        Returns
        -------
        PredictionBatch
        """
        predictions = []
        for sym in symbols:
            try:
                predictions.append(self.predict(feature_df, sym, version))
            except ModelNotFoundError as exc:
                logger.warning("No model found for %s: %s", sym, exc)
            except (FeatureValidationError, ModelPredictionError) as exc:
                logger.error("Prediction error for %s: %s", sym, exc)

        return PredictionBatch(predictions=predictions)

    def list_versions(self, symbol: str) -> List[str]:
        """Return all saved version tags for *symbol*, sorted ascending."""
        clean = sanitise_symbol(symbol)
        symbol_dir = self._model_dir / clean
        if not symbol_dir.exists():
            return []
        versions = sorted(
            p.stem for p in symbol_dir.glob("*.pkl") if p.stem != "latest"
        )
        return versions

    def latest_version(self, symbol: str) -> Optional[str]:
        """Return the latest version tag or ``None`` if no model exists."""
        clean = sanitise_symbol(symbol)
        latest_file = self._model_dir / clean / "latest.txt"
        if not latest_file.exists():
            return None
        return latest_file.read_text(encoding="utf-8").strip()

    # ── Internal helpers ───────────────────────────────────────────────────

    def _load(self, symbol: str, version: Optional[str]) -> _ModelBundle:
        """Load (or return cached) model bundle for *symbol* + *version*."""
        resolved_version = version or self._resolve_latest(symbol)
        cache_key = (symbol, resolved_version)

        if cache_key in _MODEL_CACHE:
            logger.debug("Cache hit for %s@%s", symbol, resolved_version)
            return _MODEL_CACHE[cache_key]

        symbol_dir = self._model_dir / symbol
        model_path = symbol_dir / f"{resolved_version}.pkl"
        meta_path = symbol_dir / f"{resolved_version}.json"

        if not model_path.exists():
            raise ModelNotFoundError(
                f"No model found for symbol='{symbol}', version='{resolved_version}'. "
                f"Expected: {model_path}"
            )

        with open(model_path, "rb") as fh:
            model = pickle.load(fh)  # noqa: S301

        metadata: dict = {}
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as fh:
                metadata = json.load(fh)

        bundle = _ModelBundle(model=model, metadata=metadata)
        _MODEL_CACHE[cache_key] = bundle
        logger.debug("Loaded model %s@%s from disk", symbol, resolved_version)
        return bundle

    def _resolve_latest(self, symbol: str) -> str:
        """Resolve the latest version string or raise ``ModelNotFoundError``."""
        latest_file = self._model_dir / symbol / "latest.txt"
        if not latest_file.exists():
            raise ModelNotFoundError(
                f"No trained model found for symbol='{symbol}'. "
                f"Run ModelTrainer.train(feature_df, '{symbol}') first."
            )
        return latest_file.read_text(encoding="utf-8").strip()

    def _prepare_input(
        self, df: pd.DataFrame, symbol: str, bundle: _ModelBundle
    ) -> pd.DataFrame:
        """Extract and validate the feature row for inference.

        Always uses the **last available row** (most recent observation).
        """
        feature_names = bundle.feature_names

        if not feature_names:
            # Fallback: re-derive feature columns from the DataFrame
            feature_names = extract_feature_columns(
                df, symbol, self.config.drop_cols
            )

        missing = [c for c in feature_names if c not in df.columns]
        if missing:
            raise FeatureValidationError(
                f"Feature columns missing from input for symbol='{symbol}': {missing}"
            )

        # Take the last non-NaN row
        X_all = df[feature_names].copy()
        valid_rows = X_all.dropna()

        if len(valid_rows) < self.config.min_rows_for_prediction:
            raise FeatureValidationError(
                f"No valid (non-NaN) feature rows available for symbol='{symbol}'."
            )

        # Most recent observation
        X_latest = valid_rows.iloc[[-1]]
        return X_latest
