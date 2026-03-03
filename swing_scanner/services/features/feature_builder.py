"""
services/features/swing_scanner.services.features.feature_builder.py
======================================
FeatureBuilder — orchestrates all feature engineering for the swing scanner.

Responsibilities:
  • Accept the unified DataFrame from the Ingestion layer
  • Detect which NSE equity symbols are present
  • For each symbol: compute all technical indicators
  • For the macro context: compute all macro/global features
  • Compute derived composite scores
  • Handle NaN safely throughout — never raise on missing data
  • Return a FeatureResult containing the enriched DataFrame + metadata

Usage::

    from swing_scanner.config.settings import AppConfig
    from swing_scanner.services.features.feature_builder import FeatureBuilder

    config  = AppConfig()
    builder = FeatureBuilder(config)
    result  = builder.build(unified_df)

    feature_df = result.feature_df    # Hand this to the ML layer
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from swing_scanner.config.settings import AppConfig
from swing_scanner.core.exceptions import (
    FeatureColumnMissingError,
    FeatureEngineeringError,
    InsufficientHistoryError,
)
from swing_scanner.core.models import FeatureResult
from swing_scanner.services.features.macro_features import (
    daily_return,
    global_market_bias,
    trend_strength,
    vix_zscore,
    volatility_score,
)
from swing_scanner.services.features.technical_indicators import (
    atr,
    macd,
    momentum,
    rsi,
    volume_spike,
)
from swing_scanner.utils.logger import get_logger


class FeatureBuilder:
    """
    Builds the complete feature matrix for the swing prediction model.

    The input is the unified OHLCV DataFrame from the Ingestion pipeline.
    Column naming follows the convention: {symbol}_{field}
    e.g. 'reliance_close', 'sp500_close', 'india_vix_close'

    The output extends that DataFrame with additional columns:
    e.g. 'reliance_rsi_14', 'reliance_macd_12_26', 'global_market_bias'

    All symbols share the same macro/global features.
    Each symbol gets its own technical indicator columns.
    """

    # Context instrument canonical names (produced by ingestion layer)
    _SP500_PREFIX    = "sp500"
    _CRUDE_PREFIX    = "crude_oil"
    _USDINR_PREFIX   = "usdinr"
    _VIX_PREFIX      = "india_vix"
    _NIFTY_PREFIX    = "nifty50"

    def __init__(self, config: AppConfig) -> None:
        self._config   = config
        self._feat_cfg = config.features
        self._logger   = get_logger(self.__class__.__name__)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def build(self, unified_df: pd.DataFrame) -> FeatureResult:
        """
        Full feature engineering pipeline.

        Parameters
        ----------
        unified_df:
            Clean, merged DataFrame from IngestionPipeline.
            Must have DatetimeIndex and columns in {symbol}_{field} format.

        Returns
        -------
        FeatureResult with enriched DataFrame and metadata.
        """
        if unified_df is None or unified_df.empty:
            raise FeatureEngineeringError("Input DataFrame is empty")

        self._logger.info(
            "=== FeatureBuilder starting — input shape: %s ===", unified_df.shape
        )

        df = unified_df.copy()
        features_added: List[str] = []
        warnings: List[str] = []

        # Collect all new columns in one dict, concat once at the end
        # to avoid DataFrame fragmentation warnings.
        new_columns: Dict[str, pd.Series] = {}

        # ── Phase 1: Macro features (shared across all symbols) ──────────────
        macro_cols, macro_new = self._build_macro_features(df, warnings)
        new_columns.update(macro_new)
        features_added.extend(macro_cols)

        # ── Phase 2: Per-symbol technical indicators ──────────────────────────
        # We need macro columns available for volatility_score, so add them
        # to a working copy before processing per-symbol features.
        df = pd.concat([df, pd.DataFrame(new_columns, index=df.index)], axis=1)
        new_columns.clear()

        symbols = self._detect_equity_symbols(df)
        self._logger.info("Detected %d equity symbols: %s", len(symbols), symbols)

        processed_symbols: List[str] = []
        per_symbol_cols: Dict[str, pd.Series] = {}

        for symbol in symbols:
            try:
                sym_cols, sym_new = self._build_symbol_features(df, symbol, warnings)
                per_symbol_cols.update(sym_new)
                features_added.extend(sym_cols)
                processed_symbols.append(symbol)
            except InsufficientHistoryError as exc:
                msg = str(exc)
                warnings.append(msg)
                self._logger.warning(msg)
            except Exception as exc:  # noqa: BLE001
                msg = f"Unexpected error building features for '{symbol}': {exc}"
                warnings.append(msg)
                self._logger.error(msg)

        # Single concat for all per-symbol columns — eliminates fragmentation
        if per_symbol_cols:
            df = pd.concat(
                [df, pd.DataFrame(per_symbol_cols, index=df.index)], axis=1
            )

        # ── Phase 3: NaN audit and cleanup ────────────────────────────────────
        df, features_added = self._audit_and_clean(df, features_added, warnings)

        result = FeatureResult(
            feature_df=df,
            symbols_processed=processed_symbols,
            features_added=features_added,
            warnings=warnings,
        )

        self._logger.info("=== %s ===", result.summary())
        return result

    # ------------------------------------------------------------------
    # Phase 1 — Macro features
    # ------------------------------------------------------------------

    def _build_macro_features(
        self,
        df: pd.DataFrame,
        warnings: List[str],
    ) -> Tuple[List[str], Dict[str, pd.Series]]:
        """
        Build all market-context features that apply globally.

        Returns
        -------
        added : list of column names that were computed
        new_cols : dict of {column_name: Series} — caller does the concat
        """
        added: List[str] = []
        new_cols: Dict[str, pd.Series] = {}
        self._logger.debug("Building macro features…")

        # ── Daily returns for each context instrument ─────────────────────────
        for prefix in [self._SP500_PREFIX, self._CRUDE_PREFIX,
                       self._USDINR_PREFIX, self._VIX_PREFIX, self._NIFTY_PREFIX]:
            col_name = f"{prefix}_close"
            if col_name not in df.columns:
                msg = f"Context column '{col_name}' missing — skipping daily return"
                warnings.append(msg)
                self._logger.warning(msg)
                continue

            ret = daily_return(df[col_name], name=prefix)
            new_cols[ret.name] = ret
            added.append(ret.name)
            self._logger.debug("  Added: %s", ret.name)

        # ── VIX z-score ───────────────────────────────────────────────────────
        vix_col = f"{self._VIX_PREFIX}_close"
        if vix_col in df.columns:
            z = vix_zscore(df[vix_col], window=self._feat_cfg.vix_window)
            new_cols[z.name] = z
            added.append(z.name)
            self._logger.debug("  Added: %s", z.name)
        else:
            warnings.append(f"'{vix_col}' missing — VIX z-score skipped")

        # ── Global Market Bias Score ──────────────────────────────────────────
        # These return columns won't be in df yet, look them up from new_cols
        sp500_ret  = new_cols.get(f"{self._SP500_PREFIX}_daily_return")
        crude_ret  = new_cols.get(f"{self._CRUDE_PREFIX}_daily_return")
        usdinr_ret = new_cols.get(f"{self._USDINR_PREFIX}_daily_return")

        if sp500_ret is not None and crude_ret is not None and usdinr_ret is not None:
            bias = global_market_bias(
                sp500_return  = sp500_ret,
                crude_return  = crude_ret,
                usdinr_return = usdinr_ret,
            )
            new_cols[bias.name] = bias
            added.append(bias.name)
            self._logger.debug("  Added: %s", bias.name)
        else:
            missing = [
                n for n, s in [
                    (f"{self._SP500_PREFIX}_daily_return",  sp500_ret),
                    (f"{self._CRUDE_PREFIX}_daily_return",  crude_ret),
                    (f"{self._USDINR_PREFIX}_daily_return", usdinr_ret),
                ] if s is None
            ]
            warnings.append(
                f"Global market bias skipped — missing columns: {missing}"
            )

        self._logger.info(
            "Macro features complete — %d features added", len(added)
        )
        return added, new_cols

    # ------------------------------------------------------------------
    # Phase 2 — Per-symbol technical indicators
    # ------------------------------------------------------------------

    def _build_symbol_features(
        self,
        df: pd.DataFrame,
        symbol: str,
        warnings: List[str],
    ) -> Tuple[List[str], Dict[str, pd.Series]]:
        """
        Build all technical indicators for one equity symbol.

        Returns
        -------
        added    : list of column names computed
        new_cols : dict of {column_name: Series} — caller does the concat
        """
        added: List[str] = []
        new_cols: Dict[str, pd.Series] = {}
        cfg = self._feat_cfg

        close  = self._require_column(df, f"{symbol}_close",  symbol)
        high   = self._get_column_or_proxy(df, f"{symbol}_high",  close, symbol, warnings)
        low    = self._get_column_or_proxy(df, f"{symbol}_low",   close, symbol, warnings)
        volume = self._get_column_optional(df, f"{symbol}_volume", symbol, warnings)

        min_rows = cfg.macd_slow + cfg.macd_signal
        if close.dropna().shape[0] < min_rows:
            raise InsufficientHistoryError(
                symbol, close.dropna().shape[0], min_rows, "MACD"
            )

        # ── RSI ───────────────────────────────────────────────────────────────
        r = rsi(close, period=cfg.rsi_period)
        col = f"{symbol}_{r.name}"
        new_cols[col] = r
        added.append(col)

        # ── MACD ──────────────────────────────────────────────────────────────
        macd_line, signal_line, histogram = macd(
            close, fast=cfg.macd_fast, slow=cfg.macd_slow, signal=cfg.macd_signal
        )
        for series in (macd_line, signal_line, histogram):
            col = f"{symbol}_{series.name}"
            new_cols[col] = series
            added.append(col)

        # ── ATR ───────────────────────────────────────────────────────────────
        atr_series = atr(high, low, close, period=cfg.atr_period)
        col = f"{symbol}_{atr_series.name}"
        new_cols[col] = atr_series
        added.append(col)

        # ── Momentum (3-day and 5-day) ────────────────────────────────────────
        for period in (cfg.momentum_short, cfg.momentum_long):
            m = momentum(close, period=period)
            col = f"{symbol}_{m.name}"
            new_cols[col] = m
            added.append(col)

        # ── Volume spike ──────────────────────────────────────────────────────
        if volume is not None:
            vs = volume_spike(volume, window=cfg.volume_spike_window)
            col = f"{symbol}_{vs.name}"
            new_cols[col] = vs
            added.append(col)
        else:
            warnings.append(
                f"'{symbol}': volume column missing — volume_spike skipped"
            )

        # ── Volatility Score ──────────────────────────────────────────────────
        # india_vix_zscore was added in the macro phase and is now in df
        vix_z_col = "india_vix_zscore"
        atr_col   = f"{symbol}_atr_{cfg.atr_period}"
        atr_series_for_vol = new_cols.get(atr_col)
        if vix_z_col in df.columns and atr_series_for_vol is not None:
            vs_score = volatility_score(df[vix_z_col], atr_series_for_vol, close)
            col = f"{symbol}_{vs_score.name}"
            new_cols[col] = vs_score
            added.append(col)

        # ── Trend Strength Score ──────────────────────────────────────────────
        ts = trend_strength(
            close,
            fast_period=cfg.trend_ema_fast,
            slow_period=cfg.trend_ema_slow,
        )
        col = f"{symbol}_{ts.name}"
        new_cols[col] = ts
        added.append(col)

        self._logger.debug(
            "'%s' — %d features added: %s", symbol, len(added), added
        )
        return added, new_cols

    # ------------------------------------------------------------------
    # Phase 3 — NaN audit
    # ------------------------------------------------------------------

    def _audit_and_clean(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        warnings: List[str],
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Drop feature columns where NaN ratio exceeds the configured threshold.
        Returns updated (df, feature_cols) so the caller list stays in sync.
        """
        existing_feat_cols = [c for c in feature_cols if c in df.columns]
        if not existing_feat_cols:
            return df, feature_cols

        nan_ratios = df[existing_feat_cols].isna().mean()
        cols_to_drop = nan_ratios[
            nan_ratios > self._feat_cfg.max_feature_nan_ratio
        ].index.tolist()

        if cols_to_drop:
            msg = (
                f"Dropping {len(cols_to_drop)} feature column(s) with >"
                f"{self._feat_cfg.max_feature_nan_ratio:.0%} NaN: {cols_to_drop}"
            )
            warnings.append(msg)
            self._logger.warning(msg)
            df = df.drop(columns=cols_to_drop)
            feature_cols = [c for c in feature_cols if c not in cols_to_drop]

        surviving = [c for c in feature_cols if c in df.columns]
        if surviving:
            overall_nan = df[surviving].isna().mean().mean()
            self._logger.info(
                "NaN audit complete — overall feature NaN rate: %.1f%%",
                overall_nan * 100,
            )
        return df, feature_cols

    # ------------------------------------------------------------------
    # Column resolution helpers
    # ------------------------------------------------------------------

    def _detect_equity_symbols(self, df: pd.DataFrame) -> List[str]:
        """
        Identify all NSE equity symbol prefixes in the DataFrame.
        A symbol is considered an equity if it has both a '_close' column
        AND is not in the known macro/context prefix list.
        """
        context_prefixes = {
            self._SP500_PREFIX, self._CRUDE_PREFIX,
            self._USDINR_PREFIX, self._VIX_PREFIX, self._NIFTY_PREFIX,
        }
        symbols: List[str] = []
        for col in df.columns:
            if col.endswith("_close"):
                prefix = col[: -len("_close")]
                if prefix not in context_prefixes:
                    symbols.append(prefix)
        return sorted(set(symbols))

    def _require_column(
        self, df: pd.DataFrame, col: str, symbol: str
    ) -> pd.Series:
        """Return column or raise FeatureColumnMissingError."""
        if col not in df.columns:
            raise FeatureColumnMissingError(col, f"required for '{symbol}' features")
        return df[col]

    def _get_column_or_proxy(
        self,
        df: pd.DataFrame,
        col: str,
        proxy: pd.Series,
        symbol: str,
        warnings: List[str],
    ) -> pd.Series:
        """Return column if present, else fall back to a proxy Series."""
        if col in df.columns:
            return df[col]
        msg = f"'{col}' missing for '{symbol}' — using close as proxy"
        warnings.append(msg)
        self._logger.debug(msg)
        return proxy

    def _get_column_optional(
        self,
        df: pd.DataFrame,
        col: str,
        symbol: str,
        warnings: List[str],
    ) -> Optional[pd.Series]:
        """Return column if present, else None."""
        if col in df.columns:
            return df[col]
        return None