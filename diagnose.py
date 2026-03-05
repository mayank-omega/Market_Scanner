"""
diagnose.py  -  Swing Scanner diagnostic tool
Run from D:\\Ai_SMS:  python diagnose.py
"""
import sys, os, time, traceback
from pathlib import Path

SEP = "=" * 62
def title(s): print(f"\n{SEP}\n  {s}\n{SEP}")
def ok(s):    print(f"  [PASS]  {s}")
def fail(s):  print(f"  [FAIL]  {s}")
def warn(s):  print(f"  [WARN]  {s}")
def info(s):  print(f"  [INFO]  {s}")

errors = []
warnings = []

# ── 1. Python ────────────────────────────────────────────────────────────────
title("1. Python environment")
v = sys.version_info
info(f"Python {v.major}.{v.minor}.{v.micro} | {sys.executable}")
if v.major == 3 and v.minor >= 10:
    ok("Python >= 3.10")
else:
    fail(f"Python {v.major}.{v.minor} is too old — need 3.10+")
    errors.append("Python too old")

# ── 2. Packages ──────────────────────────────────────────────────────────────
title("2. Required packages")
PKGS = [
    "fastapi","uvicorn","pydantic","pydantic_settings",
    "pandas","numpy","yfinance","pyarrow",
    "sklearn","xgboost","lightgbm","joblib",
    "requests","streamlit","plotly",
]
for pkg in PKGS:
    try:
        m = __import__(pkg)
        ver = getattr(m, "__version__", "?")
        ok(f"{pkg}=={ver}")
    except ImportError:
        fail(f"{pkg} NOT installed  ->  pip install {pkg}")
        errors.append(f"missing package: {pkg}")

# ── 3. Project files ─────────────────────────────────────────────────────────
title("3. Key project files")
root = Path(".")
KEY = [
    "main.py",
    "swing_scanner/api/app.py",
    "swing_scanner/api/services/data_pipeline.py",
    "swing_scanner/api/services/model_registry.py",
    "swing_scanner/api/services/prediction_service.py",
    "swing_scanner/api/services/scan_service.py",
    "swing_scanner/config/settings.py",
    "swing_scanner/services/ingestion/pipeline.py",
    "swing_scanner/services/features/feature_builder.py",
    "swing_scanner/services/ml/trainer.py",
    "swing_scanner/services/ml/predictor.py",
]
for f in KEY:
    p = root / f
    (ok if p.exists() else fail)(f"{f}  {'OK' if p.exists() else 'MISSING'}")
    if not p.exists():
        errors.append(f"missing: {f}")

# ── 4. Models ────────────────────────────────────────────────────────────────
title("4. Trained models")
models_dir = root / "models"
if not models_dir.exists():
    fail("models/ directory missing — run:  python main.py train")
    errors.append("no models dir")
else:
    found = []
    for sym_dir in sorted(models_dir.iterdir()):
        if not sym_dir.is_dir(): continue
        latest = sym_dir / "latest.txt"
        if latest.exists():
            ver = latest.read_text().strip()
            pkl = sym_dir / f"{ver}.pkl"
            if pkl.exists():
                ok(f"models/{sym_dir.name}/{ver}.pkl  ({pkl.stat().st_size//1024} KB)")
                found.append(sym_dir.name)
            else:
                fail(f"models/{sym_dir.name}/latest.txt -> {ver}.pkl  NOT FOUND")
                errors.append(f"model pkl missing: {sym_dir.name}")
        else:
            warn(f"models/{sym_dir.name}/  no latest.txt")
    if not found:
        fail("No valid models found")
        errors.append("no trained models")
    else:
        info(f"Found {len(found)} model(s): {found}")

# ── 5. Parquet cache ─────────────────────────────────────────────────────────
title("5. Data cache (parquet)")
import datetime
parquet_paths = [
    root / "swing_scanner" / "data" / "unified_ohlcv.parquet",
    root / "data" / "unified_ohlcv.parquet",
]
parquet_found = None
for p in parquet_paths:
    if p.exists():
        mtime = datetime.datetime.fromtimestamp(p.stat().st_mtime)
        age_h = (datetime.datetime.now() - mtime).total_seconds() / 3600
        size_kb = p.stat().st_size // 1024
        if age_h < 24:
            ok(f"{p}  ({size_kb} KB, {age_h:.1f}h old — FRESH)")
        else:
            warn(f"{p}  ({size_kb} KB, {age_h:.1f}h old — STALE)")
            warnings.append("parquet stale")
        parquet_found = p
        break
if not parquet_found:
    warn("No parquet found — first /scan will do a live download (~60s, will timeout!)")
    warn("FIX: python main.py ingest    (creates the parquet cache)")
    warnings.append("no parquet - scan will timeout")

# ── 6. Config ────────────────────────────────────────────────────────────────
title("6. App config")
try:
    sys.path.insert(0, str(root.resolve()))
    from swing_scanner.config.settings import app_config as cfg
    ok("AppConfig loaded")
    info(f"data_dir      = {cfg.data_dir}")
    info(f"NSE symbols   = {len(cfg.symbols.NSE_EQUITIES)}: {cfg.symbols.NSE_EQUITIES[:3]}...")
    info(f"Lookback days = {cfg.ingestion.default_lookback_days}")
except Exception as e:
    fail(f"AppConfig failed: {e}")
    errors.append(f"config error: {e}")
    traceback.print_exc()
    cfg = None

# ── 7. Model registry ────────────────────────────────────────────────────────
title("7. Model registry")
try:
    from swing_scanner.api.services.model_registry import ModelRegistry
    reg = ModelRegistry(root / "models")
    reg.load_all()
    syms = reg.loaded_symbols
    if syms:
        ok(f"Registry loaded {len(syms)} model(s): {syms}")
    else:
        fail("Registry loaded 0 models — models exist on disk but registry can't read them")
        fail("  -> Replace model_registry.py with the fixed version from Claude")
        errors.append("registry loads 0 models")
except Exception as e:
    fail(f"ModelRegistry error: {e}")
    errors.append(f"registry error: {e}")
    traceback.print_exc()

# ── 8. Data pipeline ─────────────────────────────────────────────────────────
title("8. Data pipeline")
if cfg and parquet_found:
    try:
        from swing_scanner.api.services.data_pipeline import DataPipeline
        pipeline = DataPipeline(cfg)
        t0 = time.time()
        df = pipeline.get_feature_df()
        elapsed = time.time() - t0
        if df is not None and not df.empty:
            ok(f"Feature df: shape={df.shape}  time={elapsed:.1f}s")
            info(f"Columns: {list(df.columns[:6])}...")
            if elapsed > 10:
                warn(f"Pipeline took {elapsed:.0f}s — this will cause /scan timeouts")
        else:
            fail("Pipeline returned empty DataFrame")
            errors.append("empty feature df")
    except Exception as e:
        fail(f"DataPipeline error: {e}")
        errors.append(f"pipeline error: {e}")
        traceback.print_exc()
else:
    if not parquet_found:
        warn("Skipping pipeline test — no parquet (would trigger 60s live download)")
        warn("Run:  python main.py ingest    to create the parquet first")
    else:
        warn("Skipping pipeline test — config failed to load")

# ── 9. API tests ─────────────────────────────────────────────────────────────
title("9. API tests (requires API running on :8000)")
try:
    import requests as req

    # Health
    r = req.get("http://localhost:8000/health", timeout=5)
    d = r.json()
    ok(f"/health  status={d.get('status')}  model_loaded={d.get('model_loaded')}  v={d.get('version')}")
    if not d.get("model_loaded"):
        fail("model_loaded=false — API can't find models")
        errors.append("API: model_loaded=false")

    # Predict
    try:
        from swing_scanner.api.services.model_registry import ModelRegistry
        reg2 = ModelRegistry(root / "models")
        reg2.load_all()
        test_sym = reg2.loaded_symbols[0].upper() if reg2.loaded_symbols else "RELIANCE"
    except:
        test_sym = "RELIANCE"

    info(f"Testing /predict/{test_sym} ...")
    t0 = time.time()
    r2 = req.get(f"http://localhost:8000/predict/{test_sym}", timeout=60)
    elapsed = time.time() - t0
    if r2.status_code == 200:
        p = r2.json()
        ok(f"/predict/{test_sym} -> direction={p.get('direction')}  conf={p.get('confidence_score'):.3f}  time={elapsed:.1f}s")
    else:
        fail(f"/predict/{test_sym} -> HTTP {r2.status_code}")
        info(f"  Response: {r2.text[:400]}")
        errors.append(f"predict HTTP {r2.status_code}")

    # Scan (min_confidence=0 to see ALL signals regardless of score)
    info("Testing /scan?top_n=5&min_confidence=0.0 ...")
    t0 = time.time()
    r3 = req.get("http://localhost:8000/scan?top_n=5&min_confidence=0.0", timeout=120)
    elapsed = time.time() - t0
    if r3.status_code == 200:
        s = r3.json()
        ok(f"/scan -> scanned={s.get('total_scanned')}  signals={s.get('total_signals')}  time={elapsed:.1f}s")
        if elapsed > 15:
            warn(f"Scan took {elapsed:.0f}s — dashboard WILL timeout at 15s!")
            warn("FIX: python main.py ingest   (creates parquet so scan takes ~2s)")
            warnings.append(f"scan too slow: {elapsed:.0f}s")
        results = s.get("results", [])
        for r in results[:3]:
            info(f"  {r.get('symbol'):<20} {r.get('direction'):<8} conf={r.get('confidence_score'):.3f}")
    else:
        fail(f"/scan -> HTTP {r3.status_code}")
        info(f"  Response: {r3.text[:400]}")
        errors.append(f"scan HTTP {r3.status_code}")

except req.exceptions.ConnectionError:
    warn("API not running on :8000")
    warn("Start it with:  python main.py serve")
except req.exceptions.Timeout:
    fail("/scan TIMED OUT — pipeline is doing a live download on every request")
    fail("FIX: python main.py ingest   then restart the API")
    errors.append("scan timeout")
except Exception as e:
    fail(f"API test error: {e}")
    traceback.print_exc()

# ── Summary ──────────────────────────────────────────────────────────────────
title("DIAGNOSIS SUMMARY")
if not errors and not warnings:
    print("\n  Everything looks good! Dashboard should work.\n")
else:
    if errors:
        print(f"\n  ERRORS ({len(errors)}) — must fix:")
        for i,e in enumerate(errors,1): print(f"    {i}. {e}")
    if warnings:
        print(f"\n  WARNINGS ({len(warnings)}) — may cause issues:")
        for i,w in enumerate(warnings,1): print(f"    {i}. {w}")
    print()
    print("  QUICK FIX SEQUENCE:")
    print("    1.  python main.py ingest    # fetch data + save parquet (~60s, do once/day)")
    print("    2.  python main.py train     # train models (if no models found)")
    print("    3.  python main.py serve     # start API")
    print("    4.  streamlit run dashboard/app.py")
    print()