# AI Swing Market Scanner — NSE India
### Layer 2: Data Ingestion Engine

---

## What is this project?

This is a **SaaS tool for Indian retail traders** that:
- Scans NSE stocks every day
- Predicts whether a stock will go **UP or DOWN over the next 2–5 days**
- Gives a **probability score** (e.g. "72% chance of upward swing") — not an exact price
- Automatically checks how accurate its past predictions were

We are building it in layers. **This is Layer 2 — the Data Engine.**
It downloads market data, cleans it, and prepares it for the AI model.

---

## What does Layer 2 actually do?

Think of it as the **data kitchen**. Before the AI can predict anything, it needs clean, organised data. This layer:

1. **Downloads** stock prices from Yahoo Finance (free, no API key needed)
2. **Downloads** global context data — S&P 500, Crude Oil, USD/INR rate, India VIX
3. **Cleans** the data — fixes missing values, removes duplicates, aligns dates
4. **Merges** everything into one single table, one row per trading day
5. **Hands it off** to the next layer (Feature Engineering)

---

## The 6-Layer System (Full Roadmap)

```
Layer 1 → Project Scaffold & Database Schema       (foundation)
Layer 2 → Data Ingestion Engine                    ← YOU ARE HERE
Layer 3 → Feature Engineering                      (create signals like RSI, MACD)
Layer 4 → ML Model — XGBoost / LightGBM           (make predictions)
Layer 5 → FastAPI — REST API                       (serve predictions via HTTP)
Layer 6 → Streamlit — Dashboard                    (trader-facing UI)
```

Each layer is built independently and connects to the next via a clean interface.

---

## Project Folder Structure — Explained

```
project/                              ← YOUR WORKING DIRECTORY. Always cd here first.
│
├── setup.py                          ← Tells Python "this is an installable package"
├── requirements.txt                  ← Libraries needed to RUN the app
├── requirements-dev.txt              ← Libraries needed to TEST and DEVELOP
├── requirements-future.txt           ← Libraries for future layers (FastAPI, Streamlit etc.)
├── run_ingestion.py                  ← The script you run to fetch data
├── README.md                         ← This file
│
└── swing_scanner/                    ← The actual Python package (all logic lives here)
    │
    ├── __init__.py                   ← Makes swing_scanner importable as a package
    │
    ├── config/                       ← All settings live here. Change tickers, dates etc. here.
    │   ├── __init__.py
    │   └── settings.py               ← Tickers, lookback days, missing value thresholds
    │
    ├── core/                         ← Shared building blocks used by all layers
    │   ├── __init__.py
    │   ├── exceptions.py             ← Custom error types (TickerFetchError etc.)
    │   └── models.py                 ← Data containers (RawTickerData, IngestionResult)
    │
    ├── services/                     ← All business logic, organised by feature
    │   ├── __init__.py
    │   └── ingestion/                ← Everything related to fetching and preparing data
    │       ├── __init__.py
    │       ├── base_fetcher.py       ← Base class: handles retries and errors for all fetchers
    │       ├── equity_fetcher.py     ← Downloads NSE stock prices (RELIANCE.NS, TCS.NS etc.)
    │       ├── context_fetcher.py    ← Downloads S&P500, Crude Oil, USD/INR, VIX, Nifty50
    │       ├── data_cleaner.py       ← Cleans one stock at a time (NaN, duplicates etc.)
    │       ├── data_merger.py        ← Combines all stocks + context into one wide table
    │       └── pipeline.py           ← THE MAIN ENTRY POINT. Calls all the above in order.
    │
    ├── utils/                        ← Small helper tools
    │   ├── __init__.py
    │   └── logger.py                 ← Logging setup (writes to console + logs/ folder)
    │
    ├── tests/                        ← Automated tests (run without internet, use fake data)
    │   ├── __init__.py
    │   └── test_ingestion.py         ← 18 tests covering cleaner, merger, config, models
    │
    ├── data/                         ← Parquet files saved here (not a Python package)
    └── logs/                         ← Log files saved here    (not a Python package)
```

---

## Why `__init__.py`? Plain English Explanation

Python needs to know which folders are **packages** (importable code)
vs plain folders (like `data/` or `logs/` which just hold files).

**The rule is simple:**
> If a folder has `.py` files you want to import → it needs `__init__.py`
> If a folder only holds data files (`.csv`, `.parquet`, `.log`) → no `__init__.py`

```
swing_scanner/          ✅ __init__.py — you import from here
├── config/             ✅ __init__.py — you import AppConfig from here
├── core/               ✅ __init__.py — you import exceptions/models from here
├── services/           ✅ __init__.py — you import services from here
│   └── ingestion/      ✅ __init__.py — you import all fetchers from here
├── utils/              ✅ __init__.py — you import get_logger from here
├── tests/              ✅ __init__.py — Python test runner needs this
│
├── data/               ❌ NO __init__.py — just holds .parquet files
└── logs/               ❌ NO __init__.py — just holds .log files
```

Each `__init__.py` is also the **front door** of its folder — it declares
what is available when someone imports from that package.

For example, `services/ingestion/__init__.py` contains:
```python
from .pipeline import IngestionPipeline
from .equity_fetcher import EquityFetcher
```
So instead of writing the full internal path, anyone can simply write:
```python
from swing_scanner.services.ingestion import IngestionPipeline
```

---

## Why `setup.py` Lives at the Project Root

```
project/              ← setup.py lives HERE (outside the package)
├── setup.py
└── swing_scanner/    ← the package it describes
    └── __init__.py
```

Think of `setup.py` as a **label on a box** — it sits *outside* the box describing what's inside.

It uses `find_packages()` which scans downward from its own location to find all packages.
If `setup.py` were *inside* `swing_scanner/`, it would scan from inside and find nothing above it,
breaking all imports outside the repo root.

After running `pip install -e .` from `project/`, Python registers `swing_scanner` globally,
so `from swing_scanner import ...` works from **anywhere** — FastAPI, Streamlit, Docker, tests.

---

## What Each Requirements File is For

| File | Use when | Contains |
|------|----------|----------|
| `requirements.txt` | Always — production | yfinance, pandas, numpy, pyarrow, pytz |
| `requirements-dev.txt` | Development and CI/CD | pytest, ruff, mypy, type stubs |
| `requirements-future.txt` | As each new layer is built | FastAPI, LightGBM, XGBoost, Streamlit, SQLAlchemy |

---

## First-Time Setup (Run Once)

```bash
# 1. Go to the project root
cd project/

# 2. Create a virtual environment (keeps your system Python clean)
python -m venv venv

# 3. Activate it
source venv/bin/activate          # Mac / Linux
venv\Scripts\activate             # Windows

# 4. Install the package + runtime dependencies
pip install -e .
pip install -r requirements.txt

# 5. Install dev/test tools
pip install -r requirements-dev.txt
```

After this, `from swing_scanner import ...` works from anywhere inside the venv.

---

## How to Run

```bash
# Always be in project/ with venv activated

# Fetch data for all 20 default NSE stocks
python run_ingestion.py

# Fetch data for specific stocks only
python run_ingestion.py --tickers RELIANCE.NS TCS.NS INFY.NS HDFCBANK.NS

# Fetch and save output as a Parquet file
python run_ingestion.py --save
# Output saved to: swing_scanner/data/unified_ohlcv.parquet

# Run all 18 unit tests (no internet needed)
python run_ingestion.py --test
```

---

## How to Verify Everything is OK

```bash
python run_ingestion.py --test
```

Expected output:
```
test_clean_drops_high_missing_column ... ok
test_clean_forward_fills_small_gaps  ... ok
test_clean_raises_insufficient_data  ... ok
...
----------------------------------------------------------------------
Ran 18 tests in 0.42s
OK
```

If you see `OK` at the end with 0 errors — everything is working correctly.

---

## What the Final Data Looks Like

After the pipeline runs, you get one table where:
- **Every row = one NSE trading day**
- **Every column = one data point for one instrument**

```
date         reliance_close  reliance_volume  tcs_close  sp500_close  india_vix_close  usdinr_close
2024-01-02   2456.30         1234567          3891.10    4742.83      14.21            83.12
2024-01-03   2471.10         987654           3910.45    4704.81      14.56            83.28
2024-01-04   2448.90         1102345          3874.20    4697.24      15.10            83.41
```

Column naming rule: always `{instrument}_{field}` in lowercase.
This table feeds directly into **Layer 3 — Feature Engineering**.

---

## Data Sources

| Data | Yahoo Finance Symbol | Column Prefix | Why we need it |
|------|---------------------|---------------|----------------|
| NSE Stocks | `RELIANCE.NS` etc. | `reliance_` | The stocks we are predicting |
| Nifty 50 | `^NSEI` | `nifty50_` | Indian market benchmark |
| S&P 500 | `^GSPC` | `sp500_` | Global market mood |
| Crude Oil | `CL=F` | `crude_oil_` | Affects Indian inflation and markets |
| USD/INR | `USDINR=X` | `usdinr_` | FII flows and import costs |
| India VIX | `^INDIAVIX` | `india_vix_` | Fear index — market uncertainty |

---

## How the Files Connect

```
run_ingestion.py
    └── calls IngestionPipeline  (pipeline.py)
                ├── EquityFetcher   → downloads NSE stocks
                │       └── BaseFetcher → handles retries if download fails
                ├── ContextFetcher  → downloads S&P500, VIX, crude, usdinr
                │       └── BaseFetcher → handles retries if download fails
                ├── DataCleaner     → cleans each stock individually
                └── DataMerger      → combines everything into one table

Every file above also uses:
    ├── settings.py   → for all configuration values
    ├── exceptions.py → for raising the right type of error
    ├── models.py     → for passing data between steps cleanly
    └── logger.py     → for writing logs to console and file
```

---

## Handoff to Layer 3 (Feature Engineering)

Layer 3 connects to this layer with exactly one line:

```python
from swing_scanner import AppConfig, IngestionPipeline

df = IngestionPipeline(AppConfig()).get_unified_dataframe()
# Layer 3 receives df here and adds RSI, MACD, Bollinger Bands etc.
```
