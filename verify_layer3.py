"""
verify_layer3.py
================
Complete health check for Layer 3 — Feature Engineering.
Run this from the project root to confirm nothing is broken.

    python verify_layer3.py

Exit code 0 = all checks passed.
Exit code 1 = one or more checks failed.

Checks performed:
    STEP 1  — Project layout         (files + __init__.py presence)
    STEP 2  — Import integrity        (every module imports cleanly)
    STEP 3  — Config sanity           (FeatureConfig values are sensible)
    STEP 4  — Individual indicators   (RSI, MACD, ATR, momentum, volume spike)
    STEP 5  — Macro features          (daily return, VIX z-score, bias, scores)
    STEP 6  — FeatureBuilder end-to-end (single symbol + multi-symbol)
    STEP 7  — Edge cases              (missing columns, empty df, short series)
    STEP 8  — Output quality          (no Inf, NaN audit, column naming)
    STEP 9  — Contract to Layer 4     (output shape and types ML expects)
    STEP 10 — Full unit test suite    (all 66 tests)
"""

from __future__ import annotations

import os
import sys
import math
import unittest
import traceback
from typing import List, Tuple

# ── Mock yfinance before any project import ──────────────────────────────────
from unittest.mock import MagicMock
sys.modules["yfinance"] = MagicMock()
# Use realpath so symlinks and different CWDs all resolve correctly
_SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, _SCRIPT_DIR)

import numpy as np
import pandas as pd

# ── Colour helpers (degrade gracefully on Windows) ───────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def ok(msg: str)   -> str: return f"  {GREEN}✅  {msg}{RESET}"
def fail(msg: str) -> str: return f"  {RED}❌  {msg}{RESET}"
def warn(msg: str) -> str: return f"  {YELLOW}⚠️   {msg}{RESET}"
def head(msg: str) -> str: return f"\n{BOLD}{CYAN}{msg}{RESET}"
def sep()          -> str: return f"{CYAN}{'─' * 62}{RESET}"

# ── Result tracking ───────────────────────────────────────────────────────────
passed: List[str] = []
failed: List[str] = []

def check(label: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(ok(label))
        passed.append(label)
    else:
        msg = f"{label}" + (f" — {detail}" if detail else "")
        print(fail(msg))
        failed.append(label)

def section(title: str) -> None:
    print(head(title))
    print(sep())


# =============================================================================
# STEP 1 — Project layout
# =============================================================================
section("STEP 1 — Project Layout")

# Always resolve ROOT from the script's own location, regardless of CWD
ROOT = os.path.dirname(os.path.realpath(__file__))
PKG  = os.path.join(ROOT, "swing_scanner")

# Guard: verify we are actually pointing at the right project root
if not os.path.isdir(PKG):
    print(f"\n{RED}ERROR: Cannot find 'swing_scanner/' package under:{RESET}")
    print(f"  {ROOT}")
    print(f"\n{YELLOW}Make sure verify_layer3.py is in the project root alongside setup.py{RESET}")
    print(f"Expected structure:")
    print(f"  project/")
    print(f"  ├── verify_layer3.py   ← run from here: python verify_layer3.py")
    print(f"  ├── setup.py")
    print(f"  └── swing_scanner/")
    sys.exit(1)

# Root-level files
for f in ["setup.py", "requirements.txt", "requirements-dev.txt",
          "requirements-future.txt", "run_ingestion.py", "conftest.py"]:
    check(f"[root] {f}", os.path.isfile(os.path.join(ROOT, f)))

# Package directories with __init__.py
pkg_dirs = [
    "swing_scanner",
    "swing_scanner/config",
    "swing_scanner/core",
    "swing_scanner/services",
    "swing_scanner/services/ingestion",
    "swing_scanner/services/features",      # ← NEW in Layer 3
    "swing_scanner/utils",
    "swing_scanner/tests",
]
for d in pkg_dirs:
    full = os.path.join(ROOT, d)
    has_init = os.path.isfile(os.path.join(full, "__init__.py"))
    check(f"[pkg]  {d}/__init__.py", has_init)

# New Layer 3 source files
l3_files = [
    "swing_scanner/services/features/__init__.py",
    "swing_scanner/services/features/technical_indicators.py",
    "swing_scanner/services/features/macro_features.py",
    "swing_scanner/services/features/feature_builder.py",
    "swing_scanner/tests/test_features.py",
]
for f in l3_files:
    check(f"[L3]   {f}", os.path.isfile(os.path.join(ROOT, f)))

# Data dirs must NOT have __init__.py
for d in ["swing_scanner/data", "swing_scanner/logs"]:
    has_no_init = not os.path.isfile(os.path.join(ROOT, d, "__init__.py"))
    check(f"[data] {d} — no __init__.py", has_no_init)


# =============================================================================
# STEP 2 — Import integrity
# =============================================================================
section("STEP 2 — Import Integrity")

imports_ok = True
try:
    from swing_scanner.config.settings import AppConfig, FeatureConfig, IngestionConfig, SymbolConfig
    check("config.settings — AppConfig, FeatureConfig, IngestionConfig, SymbolConfig", True)
except Exception as e:
    check("config.settings imports", False, str(e)); imports_ok = False

try:
    from swing_scanner.core.exceptions import (
        FeatureEngineeringError, InsufficientHistoryError, FeatureColumnMissingError,
        IngestionError, TickerFetchError,
    )
    check("core.exceptions — all exception classes", True)
except Exception as e:
    check("core.exceptions imports", False, str(e)); imports_ok = False

try:
    from swing_scanner.core.models import FeatureResult, RawTickerData, IngestionResult
    check("core.models — FeatureResult, RawTickerData, IngestionResult", True)
except Exception as e:
    check("core.models imports", False, str(e)); imports_ok = False

try:
    from swing_scanner.services.features.technical_indicators import (
        rsi, macd, atr, momentum, volume_spike
    )
    check("features.technical_indicators — rsi, macd, atr, momentum, volume_spike", True)
except Exception as e:
    check("technical_indicators imports", False, str(e)); imports_ok = False

try:
    from swing_scanner.services.features.macro_features import (
        daily_return, vix_zscore, global_market_bias, volatility_score, trend_strength
    )
    check("features.macro_features — all 5 functions", True)
except Exception as e:
    check("macro_features imports", False, str(e)); imports_ok = False

try:
    from swing_scanner.services.features.feature_builder import FeatureBuilder
    check("features.swing_scanner.services.features.feature_builder — FeatureBuilder", True)
except Exception as e:
    check("swing_scanner.services.features.feature_builder import", False, str(e)); imports_ok = False

try:
    from swing_scanner.services.features import (
        FeatureBuilder, rsi, macd, atr, momentum, volume_spike,
        daily_return, vix_zscore, global_market_bias, volatility_score, trend_strength,
    )
    check("services.features __init__ — all exports", True)
except Exception as e:
    check("services.features __init__", False, str(e)); imports_ok = False

if not imports_ok:
    print(fail("Import errors detected — stopping verification"))
    sys.exit(1)


# =============================================================================
# STEP 3 — Config sanity
# =============================================================================
section("STEP 3 — Config Sanity")

cfg = AppConfig()
fc  = cfg.features

check("FeatureConfig exists on AppConfig",     hasattr(cfg, "features"))
check("rsi_period is positive int",            isinstance(fc.rsi_period, int) and fc.rsi_period > 0)
check("macd_fast < macd_slow",                 fc.macd_fast < fc.macd_slow)
check("macd_signal > 0",                       fc.macd_signal > 0)
check("atr_period > 0",                        fc.atr_period > 0)
check("momentum_short < momentum_long",        fc.momentum_short < fc.momentum_long)
check("volume_spike_window >= 10",             fc.volume_spike_window >= 10)
check("vix_window >= 30",                      fc.vix_window >= 30)
check("trend_ema_fast < trend_ema_slow",       fc.trend_ema_fast < fc.trend_ema_slow)
check("max_feature_nan_ratio in (0, 1)",       0 < fc.max_feature_nan_ratio < 1)
check("min_feature_rows > 0",                  fc.min_feature_rows > 0)


# =============================================================================
# Shared test data
# =============================================================================
def _make_close(n=250, seed=42) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="B")
    return pd.Series(np.abs(100 + rng.normal(0,1,n).cumsum()) + 20, index=idx, name="close")

def _make_unified_df(n=250, symbol="reliance", seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="B")
    close  = np.abs(100 + rng.normal(0,1,n).cumsum()) + 50
    return pd.DataFrame({
        f"{symbol}_open":    close - 0.5,
        f"{symbol}_high":    close + rng.uniform(0.5, 3, n),
        f"{symbol}_low":     close - rng.uniform(0.5, 3, n),
        f"{symbol}_close":   close,
        f"{symbol}_volume":  rng.integers(500_000, 5_000_000, n).astype(float),
        "sp500_close":       np.abs(4000 + rng.normal(0,10,n).cumsum()),
        "crude_oil_close":   np.abs(80   + rng.normal(0,1,n).cumsum()),
        "usdinr_close":      np.abs(83   + rng.normal(0,0.1,n).cumsum()),
        "india_vix_close":   np.abs(15   + rng.uniform(0,5,n)),
        "nifty50_close":     np.abs(18000 + rng.normal(0,50,n).cumsum()),
    }, index=idx)


# =============================================================================
# STEP 4 — Individual technical indicators
# =============================================================================
section("STEP 4 — Technical Indicators")

close = _make_close()
rng_  = np.random.default_rng(0)
high  = close + rng_.uniform(0.5, 2, len(close))
low   = close - rng_.uniform(0.5, 2, len(close))
vol   = pd.Series(rng_.integers(500_000, 5_000_000, len(close)).astype(float), index=close.index)

# RSI
r = rsi(close, period=14)
check("RSI — correct name",              r.name == "rsi_14")
check("RSI — values in [0, 100]",        (r.dropna() >= 0).all() and (r.dropna() <= 100).all())
check("RSI — first 14 rows are NaN",     r.iloc[:14].isna().all())
check("RSI — has non-NaN values",        r.dropna().shape[0] > 0)

# MACD
ml, sl, hl = macd(close, fast=12, slow=26, signal=9)
check("MACD — line name",                ml.name == "macd_12_26")
check("MACD — signal name",              sl.name == "macd_signal_9")
check("MACD — histogram name",           hl.name == "macd_hist_12_26_9")
hist_diff = (ml - sl - hl).dropna().abs().max()
check("MACD — histogram = line - signal",hist_diff < 1e-9, f"max diff={hist_diff:.2e}")
check("MACD — line NaN warmup",          ml.iloc[:25].isna().all())

# ATR
a = atr(high, low, close, period=14)
check("ATR — correct name",              a.name == "atr_14")
check("ATR — non-negative",              (a.dropna() >= 0).all())
check("ATR — first row NaN",             pd.isna(a.iloc[0]))

# Momentum
m3 = momentum(close, period=3)
m5 = momentum(close, period=5)
check("Momentum 3d — name",             m3.name == "momentum_3d")
check("Momentum 5d — name",             m5.name == "momentum_5d")
check("Momentum 3d — NaN warmup",       m3.iloc[:3].isna().all())
check("Momentum 3d — correct value",    abs(m3.iloc[3] - (close.iloc[3]/close.iloc[0]-1)*100) < 1e-6)

# Volume spike
vs = volume_spike(vol, window=20)
check("Volume spike — name",            vs.name == "volume_spike_20")
check("Volume spike — positive values", (vs.dropna() > 0).all())
check("Volume spike — NaN warmup",      vs.iloc[:19].isna().all())


# =============================================================================
# STEP 5 — Macro features
# =============================================================================
section("STEP 5 — Macro Features")

price = _make_close(300)

# Daily return
dr = daily_return(price, "sp500")
check("daily_return — name",            dr.name == "sp500_daily_return")
check("daily_return — first row NaN",   pd.isna(dr.iloc[0]))
simple = pd.Series([100.0, 110.0])
check("daily_return — correct value",   abs(daily_return(simple,"x").iloc[1] - 10.0) < 1e-9)

# VIX z-score
vz = vix_zscore(price, window=100)
check("vix_zscore — name",              vz.name == "india_vix_zscore")
check("vix_zscore — finite after warmup", np.isfinite(vz.dropna()).all())

# Global market bias
sp_r  = pd.Series(np.random.default_rng(1).normal(0,1,200))
cr_r  = pd.Series(np.random.default_rng(2).normal(0,2,200))
fx_r  = pd.Series(np.random.default_rng(3).normal(0,0.3,200))
bias  = global_market_bias(sp_r, cr_r, fx_r)
check("global_market_bias — name",      bias.name == "global_market_bias")
check("global_market_bias — bounded",   (bias.abs() <= 1.01).all())
pos_bias = global_market_bias(pd.Series([5.0]*10), pd.Series([0.0]*10), pd.Series([0.0]*10))
check("global_market_bias — S&P up → positive", (pos_bias > 0).all())
neg_bias = global_market_bias(pd.Series([-5.0]*10), pd.Series([0.0]*10), pd.Series([0.0]*10))
check("global_market_bias — S&P down → negative", (neg_bias < 0).all())

# Volatility score
vix_z = pd.Series(np.random.default_rng(4).normal(0,1,200))
atr_s = pd.Series(np.random.default_rng(5).uniform(1,5,200))
cls_s = _make_close(200)
vs_sc = volatility_score(vix_z, atr_s, cls_s)
check("volatility_score — name",        vs_sc.name == "volatility_score")
check("volatility_score — in (0,1)",    ((vs_sc.dropna() > 0) & (vs_sc.dropna() < 1)).all())

# Trend strength
ts = trend_strength(_make_close(200), fast_period=10, slow_period=30)
check("trend_strength — name",          ts.name == "trend_strength")
check("trend_strength — bounded",       (ts.dropna().abs() <= 1.01).all())
rising = pd.Series(np.linspace(100,200,150), index=pd.date_range("2023-01-01",periods=150,freq="B"))
ts_up  = trend_strength(rising, 10, 30).dropna()
check("trend_strength — uptrend positive", (ts_up > 0).all())


# =============================================================================
# STEP 6 — FeatureBuilder end-to-end
# =============================================================================
section("STEP 6 — FeatureBuilder End-to-End")

builder = FeatureBuilder(AppConfig())
df_one  = _make_unified_df(250, "reliance")
result  = builder.build(df_one)

check("build() returns FeatureResult",   isinstance(result, FeatureResult))
check("row count preserved",             len(result.feature_df) == len(df_one))
check("column count increased",          result.feature_df.shape[1] > df_one.shape[1])
check("symbols_processed populated",     len(result.symbols_processed) > 0)
check("features_added populated",        len(result.features_added) > 0)
check("'reliance' in symbols_processed", "reliance" in result.symbols_processed)
check("DatetimeIndex preserved",         isinstance(result.feature_df.index, pd.DatetimeIndex))
check("index monotonic increasing",      result.feature_df.index.is_monotonic_increasing)

# All original columns must still be present
for col in df_one.columns:
    check(f"original col preserved: {col}", col in result.feature_df.columns)

# Every expected technical feature column
expected_tech = [
    "reliance_rsi_14",
    "reliance_macd_12_26",
    "reliance_macd_signal_9",
    "reliance_macd_hist_12_26_9",
    "reliance_atr_14",
    "reliance_momentum_3d",
    "reliance_momentum_5d",
    "reliance_volume_spike_20",
    "reliance_trend_strength",
    "reliance_volatility_score",
]
for col in expected_tech:
    check(f"technical feature: {col}", col in result.feature_df.columns)

# Every expected macro feature
expected_macro = [
    "sp500_daily_return",
    "crude_oil_daily_return",
    "usdinr_daily_return",
    "india_vix_daily_return",
    "nifty50_daily_return",
    "india_vix_zscore",
    "global_market_bias",
]
for col in expected_macro:
    check(f"macro feature: {col}", col in result.feature_df.columns)

# Multi-symbol
df_two = pd.concat([
    _make_unified_df(250, "reliance", seed=42),
    _make_unified_df(250, "tcs",      seed=99)[["tcs_open","tcs_high","tcs_low","tcs_close","tcs_volume"]]
], axis=1)
result2 = builder.build(df_two)
check("multi-symbol: both processed",    set(["reliance","tcs"]).issubset(set(result2.symbols_processed)))
check("multi-symbol: reliance cols",     any(c.startswith("reliance_rsi") for c in result2.feature_df.columns))
check("multi-symbol: tcs cols",          any(c.startswith("tcs_rsi")      for c in result2.feature_df.columns))
check("multi-symbol: macro not doubled", result2.feature_df.columns.tolist().count("global_market_bias") == 1)


# =============================================================================
# STEP 7 — Edge cases
# =============================================================================
section("STEP 7 — Edge Cases")

# Empty DataFrame raises
try:
    builder.build(pd.DataFrame())
    check("empty df raises FeatureEngineeringError", False, "did not raise")
except FeatureEngineeringError:
    check("empty df raises FeatureEngineeringError", True)
except Exception as e:
    check("empty df raises FeatureEngineeringError", False, str(e))

# Missing volume column — should warn, not raise
df_no_vol = df_one.drop(columns=["reliance_volume"])
try:
    r_no_vol = builder.build(df_no_vol)
    check("missing volume — no crash",    True)
    check("missing volume — warning issued",
          any("volume" in w.lower() for w in r_no_vol.warnings))
except Exception as e:
    check("missing volume — no crash", False, str(e))

# Missing context column — should warn, not raise
df_no_vix = df_one.drop(columns=["india_vix_close"])
try:
    r_no_vix = builder.build(df_no_vix)
    check("missing india_vix_close — no crash", True)
except Exception as e:
    check("missing india_vix_close — no crash", False, str(e))

# Short series — too few rows for MACD (need 35+)
df_short = df_one.iloc[:20].copy()
try:
    r_short = builder.build(df_short)
    # Should either produce warnings or raise InsufficientHistoryError
    check("very short df (20 rows) — handled gracefully", True)
except (InsufficientHistoryError, FeatureEngineeringError):
    check("very short df (20 rows) — handled gracefully", True)
except Exception as e:
    check("very short df (20 rows) — handled gracefully", False, str(e))

# RSI on too-short series returns NaN (not raise)
short_close = _make_close(5)
r_short_rsi = rsi(short_close, period=14)
check("RSI short series — returns NaN not raise", r_short_rsi.isna().all())

# NaN in input close — forward-fill should handle it
df_with_nan = df_one.copy()
df_with_nan.loc[df_with_nan.index[50:53], "reliance_close"] = np.nan
try:
    r_nan = builder.build(df_with_nan)
    check("NaN in close — builder handles gracefully", True)
except Exception as e:
    check("NaN in close — builder handles gracefully", False, str(e))


# =============================================================================
# STEP 8 — Output quality
# =============================================================================
section("STEP 8 — Output Quality")

feat_df   = result.feature_df
feat_cols = [c for c in result.features_added if c in feat_df.columns]

# No Inf values anywhere
has_inf = np.isinf(feat_df[feat_cols].select_dtypes("number")).any().any()
check("no Inf values in any feature column", not has_inf)

# RSI strictly bounded
rsi_col = "reliance_rsi_14"
if rsi_col in feat_df.columns:
    rsi_vals = feat_df[rsi_col].dropna()
    check("RSI in [0, 100]", (rsi_vals >= 0).all() and (rsi_vals <= 100).all())

# Volatility score bounded
vs_col = "reliance_volatility_score"
if vs_col in feat_df.columns:
    vs_vals = feat_df[vs_col].dropna()
    check("volatility_score in (0, 1)", ((vs_vals > 0) & (vs_vals < 1)).all())

# Global market bias bounded
if "global_market_bias" in feat_df.columns:
    bias_vals = feat_df["global_market_bias"].dropna()
    check("global_market_bias in [-1, 1]", (bias_vals.abs() <= 1.01).all())

# Trend strength bounded
ts_col = "reliance_trend_strength"
if ts_col in feat_df.columns:
    ts_vals = feat_df[ts_col].dropna()
    check("trend_strength in [-1, 1]", (ts_vals.abs() <= 1.01).all())

# Column naming convention: all new cols follow {symbol}_{feature} or standalone macro
for col in result.features_added:
    if col not in feat_df.columns:
        continue
    has_underscore = "_" in col
    check(f"column naming convention: {col}", has_underscore, "missing underscore")

# Overall NaN rate in features
nan_rate = feat_df[feat_cols].isna().mean().mean() * 100
check(f"overall feature NaN rate < 20% (actual: {nan_rate:.1f}%)", nan_rate < 20)

# summary() method works
summary = result.summary()
check("FeatureResult.summary() returns string",  isinstance(summary, str))
check("summary contains 'FeatureResult'",        "FeatureResult" in summary)
check("summary contains row count",              "rows=" in summary)
check("summary contains feature count",          "features_added=" in summary)


# =============================================================================
# STEP 9 — Contract to Layer 4 (ML model)
# =============================================================================
section("STEP 9 — Contract to Layer 4 (ML Model)")

# The ML layer will call FeatureBuilder.build() and expect:
# 1. DatetimeIndex
# 2. float64 feature columns (no object/string columns in feature set)
# 3. At least one target-able close column per symbol
# 4. Enough rows for train/test split

check("output has DatetimeIndex",
      isinstance(result.feature_df.index, pd.DatetimeIndex))

feat_dtypes = feat_df[feat_cols].dtypes
# Check dtype kind: 'f'=float, 'i'=int, 'u'=unsigned int — all are numeric
non_numeric = feat_dtypes[~feat_dtypes.map(lambda d: d.kind in ('f', 'i', 'u'))]
check("all feature columns are numeric",
      len(non_numeric) == 0,
      f"non-numeric: {list(non_numeric.index)}" if len(non_numeric) else "")

check(f"enough rows for ML (≥100, actual={len(feat_df)})",
      len(feat_df) >= 100)

close_cols = [c for c in feat_df.columns if c.endswith("_close")]
check(f"close columns present for target creation ({len(close_cols)} found)",
      len(close_cols) > 0)

# Verify Layer 4 can access features via standard pandas
try:
    X = feat_df[feat_cols].dropna()
    check(f"feature matrix extractable — shape {X.shape}", len(X) > 0)
except Exception as e:
    check("feature matrix extractable", False, str(e))

# Verify handoff one-liner works
try:
    from swing_scanner.services.features import FeatureBuilder as FB
    fb    = FB(AppConfig())
    res   = fb.build(_make_unified_df(250))
    df_ml = res.feature_df
    check("Layer 4 handoff one-liner works", not df_ml.empty)
except Exception as e:
    check("Layer 4 handoff one-liner works", False, str(e))


# =============================================================================
# STEP 10 — Full unit test suite
# =============================================================================
section("STEP 10 — Unit Test Suite")

loader  = unittest.TestLoader()
suite   = loader.discover(
    os.path.join(ROOT, "swing_scanner", "tests"),
    pattern="test_*.py"
)
stream  = open(os.devnull, "w")
runner  = unittest.TextTestRunner(verbosity=0, stream=stream, buffer=True)
res_ut  = runner.run(suite)
stream.close()

total  = res_ut.testsRun
nfail  = len(res_ut.failures) + len(res_ut.errors)
npassed = total - nfail

check(f"all {total} unit tests passed ({npassed} passed, {nfail} failed)",
      nfail == 0)

if res_ut.failures:
    for test, tb in res_ut.failures:
        print(warn(f"  FAIL: {test}"))
        print(f"    {tb.splitlines()[-1]}")
if res_ut.errors:
    for test, tb in res_ut.errors:
        print(warn(f"  ERROR: {test}"))
        print(f"    {tb.splitlines()[-1]}")


# =============================================================================
# FINAL SUMMARY
# =============================================================================
total_checks = len(passed) + len(failed)
print(f"\n{sep()}")
print(f"{BOLD}  VERIFICATION SUMMARY{RESET}")
print(sep())
print(f"  Total checks : {total_checks}")
print(f"  {GREEN}Passed       : {len(passed)}{RESET}")
print(f"  {RED if failed else GREEN}Failed       : {len(failed)}{RESET}")

if failed:
    print(f"\n  {RED}{BOLD}Failed checks:{RESET}")
    for f_item in failed:
        print(f"    {RED}• {f_item}{RESET}")
    print(f"\n{sep()}")
    print(f"  {RED}{BOLD}❌  LAYER 3 VERIFICATION FAILED{RESET}")
    print(sep())
    sys.exit(1)
else:
    print(f"\n{sep()}")
    print(f"  {GREEN}{BOLD}✅  ALL CHECKS PASSED — Layer 3 is healthy{RESET}")
    print(f"  {GREEN}    Ready to build Layer 4 (ML Model){RESET}")
    print(sep())
    sys.exit(0)
