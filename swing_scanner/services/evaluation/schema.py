"""
services/evaluation/schema.py
==============================
SQLite schema definitions and DDL for the Evaluation Engine.

All table definitions live here — never scattered across business logic.
Schema changes must be made here and reflected in SCHEMA_VERSION.
"""

from __future__ import annotations

# Bump this when any table definition changes.
SCHEMA_VERSION = 1

# ── DDL statements ────────────────────────────────────────────────────────────

CREATE_PREDICTIONS_TABLE = """
CREATE TABLE IF NOT EXISTS predictions (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_date     TEXT    NOT NULL,           -- ISO-8601 date: YYYY-MM-DD
    symbol              TEXT    NOT NULL,           -- e.g. RELIANCE
    predicted_direction TEXT    NOT NULL,           -- BULLISH | BEARISH
    bullish_probability REAL    NOT NULL,
    bearish_probability REAL    NOT NULL,
    confidence_level    TEXT    NOT NULL,           -- Low | Medium | High
    confidence_score    REAL    NOT NULL,           -- max(bull, bear) probability
    risk_score          INTEGER NOT NULL,           -- 1-10
    model_version       TEXT    NOT NULL,
    horizon_days        INTEGER NOT NULL DEFAULT 3,
    evaluation_date     TEXT    GENERATED ALWAYS AS (
                            date(prediction_date, '+' || horizon_days || ' days')
                        ) STORED,
    created_at          TEXT    NOT NULL DEFAULT (datetime('now'))
);
"""

CREATE_OUTCOMES_TABLE = """
CREATE TABLE IF NOT EXISTS outcomes (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id       INTEGER NOT NULL UNIQUE,
    symbol              TEXT    NOT NULL,
    prediction_date     TEXT    NOT NULL,
    evaluation_date     TEXT    NOT NULL,
    predicted_direction TEXT    NOT NULL,
    actual_direction    TEXT    NOT NULL,           -- BULLISH | BEARISH
    price_at_prediction REAL    NOT NULL,
    price_at_evaluation REAL    NOT NULL,
    price_change_pct    REAL    NOT NULL,
    is_correct          INTEGER NOT NULL,           -- 1 = correct, 0 = wrong
    confidence_level    TEXT    NOT NULL,
    confidence_score    REAL    NOT NULL,
    risk_score          INTEGER NOT NULL,
    evaluated_at        TEXT    NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (prediction_id) REFERENCES predictions(id)
);
"""

CREATE_METRICS_SNAPSHOTS_TABLE = """
CREATE TABLE IF NOT EXISTS metrics_snapshots (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_date           TEXT    NOT NULL,
    symbol                  TEXT,                   -- NULL = all symbols aggregate
    window_days             INTEGER NOT NULL,       -- e.g. 30 for rolling-30
    total_evaluated         INTEGER NOT NULL,
    correct                 INTEGER NOT NULL,
    accuracy                REAL    NOT NULL,
    precision_score         REAL,                   -- may be NULL if no positives
    recall_score            REAL,                   -- may be NULL if no positives
    high_conf_total         INTEGER NOT NULL,
    high_conf_correct       INTEGER NOT NULL,
    high_conf_accuracy      REAL,
    created_at              TEXT    NOT NULL DEFAULT (datetime('now'))
);
"""

CREATE_SCHEMA_VERSION_TABLE = """
CREATE TABLE IF NOT EXISTS schema_version (
    version     INTEGER NOT NULL,
    applied_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);
"""

# Indices for common query patterns
CREATE_INDICES = [
    "CREATE INDEX IF NOT EXISTS idx_predictions_symbol_date "
    "ON predictions(symbol, prediction_date);",

    "CREATE INDEX IF NOT EXISTS idx_predictions_eval_date "
    "ON predictions(evaluation_date);",

    "CREATE INDEX IF NOT EXISTS idx_outcomes_symbol "
    "ON outcomes(symbol);",

    "CREATE INDEX IF NOT EXISTS idx_outcomes_eval_date "
    "ON outcomes(evaluation_date);",

    "CREATE INDEX IF NOT EXISTS idx_outcomes_confidence "
    "ON outcomes(confidence_level);",
]

ALL_DDL = [
    CREATE_SCHEMA_VERSION_TABLE,
    CREATE_PREDICTIONS_TABLE,
    CREATE_OUTCOMES_TABLE,
    CREATE_METRICS_SNAPSHOTS_TABLE,
    *CREATE_INDICES,
]
