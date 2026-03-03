"""
api/services/prediction_service.py
====================================
PredictionService — runs inference for a single NSE stock.

Contract:
  - Accepts a symbol (e.g. "RELIANCE.NS")
  - Pulls latest feature row from DataPipeline
  - Calls the symbol's model to get bullish probability
  - Returns a fully populated PredictionResponse

No ML training here — only inference on pre-trained models.
"""
from __future__ import annotations

import logging
import math
from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd

from swing_scanner.api.models.schemas import (
    ConfidenceLevel,
    MacroSnapshot,
    PredictionResponse,
    SignalDirection,
    TechnicalSnapshot,
)
from swing_scanner.api.services.data_pipeline import DataPipeline
from swing_scanner.api.services.model_registry import ModelRegistry
from swing_scanner.config.settings import AppConfig

logger = logging.getLogger(__name__)

# Symbols that appear in feature column prefixes (strip .NS suffix)
def _col_prefix(symbol: str) -> str:
    return symbol.replace(".NS", "").lower()


class PredictionService:
    """
    Runs model inference for a single stock.

    Parameters
    ----------
    registry : ModelRegistry
        Loaded model registry.
    pipeline : DataPipeline
        Feature data source.
    config   : AppConfig
        Application configuration.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        pipeline: DataPipeline,
        config:   AppConfig,
    ) -> None:
        self._registry = registry
        self._pipeline = pipeline
        self._cfg      = config

    # ── Public API ────────────────────────────────────────────────────────

    def predict(self, symbol: str) -> PredictionResponse:
        """
        Generate a swing trade prediction for *symbol*.

        Raises
        ------
        ValueError
            If the symbol has no trained model or no feature data.
        RuntimeError
            If the data pipeline fails.
        """
        canonical = self._canonical(symbol)

        # 1. Get feature data
        feature_df = self._pipeline.get_feature_df()
        if feature_df.empty:
            raise RuntimeError("Feature DataFrame is empty — data pipeline may have failed")

        # 2. Get model
        model = self._registry.get_model(canonical)
        meta  = self._registry.get_meta(canonical)

        # 3. Extract latest feature row for this symbol
        prefix = _col_prefix(canonical)
        latest = self._extract_latest_row(feature_df, prefix)
        as_of  = _extract_date(feature_df)

        # 4. Run inference (or use mock if model not loaded)
        bull_prob, model_version = self._run_inference(
            model=model,
            meta=meta,
            feature_row=latest,
            feature_df=feature_df,
            prefix=prefix,
        )

        # 5. Build response
        direction        = self._direction(bull_prob)
        conf_level, conf_score = self._confidence(bull_prob)
        risk_score       = self._risk_score(bull_prob, latest)
        hold_days        = meta.hold_days if meta else 3
        expected_move    = self._expected_move(bull_prob, latest, prefix)
        current_price    = self._current_price(feature_df, prefix)
        target, stop     = self._price_targets(current_price, expected_move)

        return PredictionResponse(
            symbol              = canonical,
            as_of_date          = as_of,
            direction           = direction,
            bullish_probability = round(bull_prob, 4),
            confidence_level    = conf_level,
            confidence_score    = round(conf_score, 4),
            risk_score          = risk_score,
            expected_move_pct   = round(expected_move, 4),
            hold_days           = hold_days,
            current_price       = current_price,
            target_price        = target,
            stop_loss_price     = stop,
            technicals          = self._technicals(latest, prefix),
            macro               = self._macro_snapshot(feature_df),
            model_version       = model_version,
            generated_at        = datetime.utcnow(),
        )

    # ── Inference ─────────────────────────────────────────────────────────

    def _run_inference(
        self,
        model,
        meta,
        feature_row: pd.Series,
        feature_df:  pd.DataFrame,
        prefix:      str,
    ) -> tuple[float, str]:
        """Return (bullish_probability, model_version)."""
        if model is None or meta is None:
            # No trained model — return neutral
            logger.debug("No model for prefix=%s — returning neutral 0.5", prefix)
            return 0.5, "no_model"

        try:
            # Build feature vector from the names the model was trained on
            if meta.feature_names:
                X = feature_row[meta.feature_names].values.reshape(1, -1)
            else:
                # Fallback: use all numeric feature columns for this symbol
                cols = [c for c in feature_df.columns
                        if c.startswith(f"{prefix}_") or c in (
                            "global_market_bias", "india_vix_zscore",
                            "sp500_daily_return", "crude_oil_daily_return",
                            "usdinr_daily_return",
                        )]
                X = feature_row[cols].values.reshape(1, -1)

            # Replace NaN with 0 (model should have been trained with same imputation)
            X = np.nan_to_num(X, nan=0.0)

            # Predict probability of class 1 (bullish)
            proba = model.predict_proba(X)
            bull_prob = float(proba[0][1])
            return bull_prob, meta.model_version

        except Exception as exc:
            logger.error("Inference failed for %s: %s", prefix, exc)
            return 0.5, "error"

    # ── Feature extraction helpers ────────────────────────────────────────

    def _extract_latest_row(self, df: pd.DataFrame, prefix: str) -> pd.Series:
        """Return the last non-NaN row of feature data."""
        tech_cols = [c for c in df.columns if c.startswith(f"{prefix}_")]
        if not tech_cols:
            return pd.Series(dtype=float)
        mask = df[tech_cols].notna().all(axis=1)
        valid = df[mask]
        if valid.empty:
            return df.iloc[-1]
        return valid.iloc[-1]

    def _current_price(self, df: pd.DataFrame, prefix: str) -> Optional[float]:
        close_col = f"{prefix}_close"
        if close_col in df.columns:
            val = df[close_col].dropna()
            if not val.empty:
                return round(float(val.iloc[-1]), 2)
        return None

    # ── Signal helpers ────────────────────────────────────────────────────

    def _direction(self, bull_prob: float) -> SignalDirection:
        if bull_prob > 0.55:   return SignalDirection.BULLISH
        if bull_prob < 0.45:   return SignalDirection.BEARISH
        return SignalDirection.NEUTRAL

    def _confidence(self, bull_prob: float) -> tuple[ConfidenceLevel, float]:
        deviation = abs(bull_prob - 0.5) * 2          # 0 → 1
        if deviation >= 0.5:
            return ConfidenceLevel.HIGH,   min(deviation, 1.0)
        if deviation >= 0.2:
            return ConfidenceLevel.MEDIUM, deviation
        return ConfidenceLevel.LOW, deviation

    def _risk_score(self, bull_prob: float, row: pd.Series) -> int:
        """1 = lowest risk, 5 = highest. Based on volatility + confidence."""
        vol = row.get("volatility_score", 0.5) if not row.empty else 0.5
        if pd.isna(vol): vol = 0.5
        confidence = abs(bull_prob - 0.5) * 2
        # High confidence + low volatility = low risk
        raw = (1.0 - confidence) * 0.5 + float(vol) * 0.5
        return max(1, min(5, round(raw * 5)))

    def _expected_move(
        self, bull_prob: float, row: pd.Series, prefix: str
    ) -> float:
        """Rough expected move estimate in % over hold period."""
        mom5 = row.get(f"{prefix}_momentum_5d", None)
        if mom5 is not None and not pd.isna(mom5):
            sign = 1.0 if bull_prob > 0.5 else -1.0
            return round(sign * abs(float(mom5)) * (bull_prob / 0.5), 2)
        return round((bull_prob - 0.5) * 10.0, 2)   # fallback heuristic

    def _price_targets(
        self, price: Optional[float], expected_move_pct: float
    ) -> tuple[Optional[float], Optional[float]]:
        if price is None:
            return None, None
        target = round(price * (1 + expected_move_pct / 100), 2)
        stop   = round(price * (1 - abs(expected_move_pct) / 100 * 0.6), 2)
        return target, stop

    # ── Snapshot builders ─────────────────────────────────────────────────

    def _technicals(self, row: pd.Series, prefix: str) -> TechnicalSnapshot:
        def g(col): 
            v = row.get(col)
            return None if (v is None or (isinstance(v, float) and math.isnan(v))) else round(float(v), 4)
        return TechnicalSnapshot(
            rsi_14           = g(f"{prefix}_rsi_14"),
            macd_histogram   = g(f"{prefix}_macd_hist_12_26_9"),
            atr_14           = g(f"{prefix}_atr_14"),
            momentum_3d      = g(f"{prefix}_momentum_3d"),
            momentum_5d      = g(f"{prefix}_momentum_5d"),
            volume_spike     = g(f"{prefix}_volume_spike_20"),
            trend_strength   = g(f"{prefix}_trend_strength"),
            volatility_score = g(f"{prefix}_volatility_score"),
        )

    def _macro_snapshot(self, df: pd.DataFrame) -> MacroSnapshot:
        def g(col):
            if col not in df.columns: return None
            v = df[col].dropna()
            if v.empty: return None
            val = float(v.iloc[-1])
            return None if math.isnan(val) else round(val, 4)
        return MacroSnapshot(
            sp500_daily_return = g("sp500_daily_return"),
            crude_oil_return   = g("crude_oil_daily_return"),
            usdinr_return      = g("usdinr_daily_return"),
            india_vix_zscore   = g("india_vix_zscore"),
            global_market_bias = g("global_market_bias"),
        )

    # ── Utilities ─────────────────────────────────────────────────────────

    def _canonical(self, symbol: str) -> str:
        """Normalise symbol — add .NS if missing."""
        s = symbol.upper()
        if "." not in s:
            return f"{s}.NS"
        return s


def _extract_date(df: pd.DataFrame) -> date:
    if isinstance(df.index, pd.DatetimeIndex) and not df.index.empty:
        return df.index[-1].date()
    return date.today()
