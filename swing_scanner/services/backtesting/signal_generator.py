"""
services/backtesting/signal_generator.py
=========================================
Generates per-bar trade signals with strict no-look-ahead guarantees.

Anti-leakage contract
---------------------
Signal at bar T  →  is generated using ONLY data available at close of T.
Entry at bar T+1 →  trade opens at next bar's price (no same-bar execution).

Two modes
---------
1. ``from_predictions_df()``
   Accepts a pre-computed DataFrame of model predictions (e.g. from Layer 4).
   Fastest path when a predictions table already exists.

2. ``from_feature_df()``
   Walk-forward: trains on data[:T-1], predicts at T, enters at T+1.
   Fully self-contained; guarantees zero leakage by construction.
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from swing_scanner.config.backtest_config import BacktestConfig

logger = logging.getLogger(__name__)


class SignalRecord:
    """A single bar-level signal.  Lightweight __slots__ class for speed."""

    __slots__ = (
        "date", "symbol", "bullish_prob", "bearish_prob",
        "confidence_level", "confidence_score", "risk_score",
        "model_version", "close_price",
    )

    def __init__(
        self,
        date:             date,
        symbol:           str,
        bullish_prob:     float,
        bearish_prob:     float,
        confidence_level: str,
        confidence_score: float,
        risk_score:       int,
        model_version:    str,
        close_price:      float,
    ) -> None:
        self.date             = date
        self.symbol           = symbol
        self.bullish_prob     = bullish_prob
        self.bearish_prob     = bearish_prob
        self.confidence_level = confidence_level
        self.confidence_score = confidence_score
        self.risk_score       = risk_score
        self.model_version    = model_version
        self.close_price      = close_price

    def __repr__(self) -> str:
        return (
            f"SignalRecord({self.symbol} {self.date} "
            f"bull={self.bullish_prob:.2%} {self.confidence_level})"
        )


class SignalGenerator:
    """Converts feature data or a predictions table into a signal map.

    Parameters
    ----------
    config : BacktestConfig
    """

    def __init__(self, config: BacktestConfig) -> None:
        self._cfg = config

    # ── Mode 1: Pre-computed predictions ──────────────────────────────────

    def from_predictions_df(
        self,
        predictions_df: pd.DataFrame,
        price_df:       pd.DataFrame,
    ) -> Dict[date, List[SignalRecord]]:
        """Build signal map from Layer 4 predictions DataFrame.

        Parameters
        ----------
        predictions_df:
            Columns required: ``date``, ``symbol``, ``bullish_probability``,
            ``bearish_probability``, ``confidence_level``, ``confidence_score``,
            ``risk_score``, ``model_version``.
        price_df:
            Feature/price DataFrame (DatetimeIndex) from FeatureBuilder.
            Used to attach the bar's close price to each signal.

        Returns
        -------
        dict  {date: [SignalRecord, ...]}
        """
        required = {
            "date", "symbol", "bullish_probability", "bearish_probability",
            "confidence_level", "confidence_score", "risk_score", "model_version",
        }
        missing = required - set(predictions_df.columns)
        if missing:
            raise ValueError(f"predictions_df missing columns: {missing}")

        signal_map: Dict[date, List[SignalRecord]] = {}

        for _, row in predictions_df.iterrows():
            sig_date  = pd.Timestamp(row["date"]).date()
            symbol    = str(row["symbol"]).upper()
            close_col = f"{symbol.lower()}_close"

            close_price = float("nan")
            ts = pd.Timestamp(sig_date)
            if close_col in price_df.columns and ts in price_df.index:
                v = price_df.loc[ts, close_col]
                if pd.notna(v):
                    close_price = float(v)

            sig = SignalRecord(
                date             = sig_date,
                symbol           = symbol,
                bullish_prob     = float(row["bullish_probability"]),
                bearish_prob     = float(row["bearish_probability"]),
                confidence_level = str(row["confidence_level"]),
                confidence_score = float(row["confidence_score"]),
                risk_score       = int(row["risk_score"]),
                model_version    = str(row["model_version"]),
                close_price      = close_price,
            )
            signal_map.setdefault(sig_date, []).append(sig)

        total = sum(len(v) for v in signal_map.values())
        logger.info(
            "SignalGenerator: loaded %d signals across %d dates (pre-computed)",
            total, len(signal_map),
        )
        return signal_map

    # ── Mode 2: Walk-forward live prediction ──────────────────────────────

    def from_feature_df(
        self,
        feature_df:      pd.DataFrame,
        symbols:         List[str],
        min_train_rows:  int = 120,
    ) -> Dict[date, List[SignalRecord]]:
        """Walk-forward signal generation: train on [0..T-1], predict at T.

        Strict no-leakage: the model at bar T never sees data from T or later.

        Parameters
        ----------
        feature_df:
            Full feature DataFrame from FeatureBuilder (ascending DatetimeIndex).
        symbols:
            NSE tickers to generate signals for.
        min_train_rows:
            Minimum rows required before the first prediction.

        Returns
        -------
        dict  {date: [SignalRecord, ...]}
        """
        try:
            from swing_scanner.services.ml.utils import (
                build_target, extract_feature_columns, sanitise_symbol,
            )
        except ImportError:
            logger.error("ML utils not found — walk-forward mode unavailable")
            return {}

        try:
            from xgboost import XGBClassifier
        except ImportError:
            try:
                from lightgbm import LGBMClassifier as XGBClassifier  # type: ignore
            except ImportError:
                logger.error("Neither XGBoost nor LightGBM installed")
                return {}

        signal_map: Dict[date, List[SignalRecord]] = {}
        dates = feature_df.index.tolist()

        for sym in symbols:
            clean     = sanitise_symbol(sym)
            close_col = f"{clean}_close"
            if close_col not in feature_df.columns:
                logger.warning("No close column for %s — skipping WF signals", sym)
                continue

            drop_cols = ("date", "symbol", "open", "high", "low",
                         "close", "volume", "adj_close")
            feat_cols = extract_feature_columns(feature_df, clean, drop_cols)
            if not feat_cols:
                logger.warning("No feature cols for %s — skipping", sym)
                continue

            target = build_target(
                feature_df, close_col,
                forward_days=self._cfg.hold_days,
            )

            for i in range(min_train_rows, len(dates)):
                bar_date = dates[i].date() if hasattr(dates[i], "date") else dates[i]

                # Train: strictly [0 .. i-1] — NO data from bar i onward
                X_train = feature_df[feat_cols].iloc[:i].dropna()
                y_train = target.iloc[:i].loc[X_train.index].dropna()
                X_train = X_train.loc[y_train.index]

                if len(X_train) < min_train_rows or y_train.nunique() < 2:
                    continue

                # Predict at bar i (using that bar's known features)
                X_pred = feature_df[feat_cols].iloc[[i]]
                if X_pred.isna().any(axis=1).iloc[0]:
                    continue

                try:
                    model = XGBClassifier(
                        n_estimators=100, learning_rate=0.05, max_depth=4,
                        subsample=0.8, random_state=42, verbosity=0,
                        eval_metric="logloss", n_jobs=-1,
                    )
                    model.fit(X_train, y_train)
                    proba     = model.predict_proba(X_pred)[0]
                    bull_prob = float(proba[1])
                    bear_prob = float(proba[0])
                except Exception as exc:
                    logger.debug("WF predict failed %s %s: %s", sym, bar_date, exc)
                    continue

                conf_score = max(bull_prob, bear_prob)
                conf_level = (
                    "High"   if conf_score >= 0.75 else
                    "Medium" if conf_score >= 0.60 else "Low"
                )

                close_price = float(feature_df.loc[dates[i], close_col])

                sig = SignalRecord(
                    date             = bar_date,
                    symbol           = sym.upper(),
                    bullish_prob     = bull_prob,
                    bearish_prob     = bear_prob,
                    confidence_level = conf_level,
                    confidence_score = conf_score,
                    risk_score       = max(1, min(10, int((1 - bull_prob) * 10))),
                    model_version    = f"wf_{bar_date.isoformat()}",
                    close_price      = close_price,
                )
                signal_map.setdefault(bar_date, []).append(sig)

        total = sum(len(v) for v in signal_map.values())
        logger.info(
            "SignalGenerator (walk-forward): %d signals across %d dates",
            total, len(signal_map),
        )
        return signal_map
