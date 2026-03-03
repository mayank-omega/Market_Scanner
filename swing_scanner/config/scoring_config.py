"""
config/scoring_config.py
========================
All tunable thresholds and risk deltas for the ConfidenceEngine.

Never hardcode numeric thresholds inside business logic — change them here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ScoringConfig:
    """Configuration for the ConfidenceEngine scoring pipeline.

    Risk deltas
    -----------
    Positive delta = adds risk points (worse).
    Negative delta = subtracts risk points (better).
    All deltas are additive contributions to ``base_risk``.
    Final raw risk is clamped to [0, 10] then rounded to int.
    """

    # ── Base risk (starting point before any dimension scoring) ───────────
    base_risk: float = 5.0
    """Neutral starting risk.  Good signals drive it down; bad ones push it up."""

    # ── Probability edge thresholds ───────────────────────────────────────
    prob_edge_high:   float = 0.20   # dominant prob >= 0.70
    prob_edge_medium: float = 0.10   # dominant prob >= 0.60

    prob_edge_high_risk_delta:   float = -2.5
    prob_edge_medium_risk_delta: float = -1.0
    prob_edge_low_risk_delta:    float = +2.0

    # ── Volatility regime thresholds ──────────────────────────────────────
    vol_extreme_threshold:  float = 0.80
    vol_high_threshold:     float = 0.60
    vol_moderate_threshold: float = 0.35

    vol_extreme_risk_delta:  float = +3.0
    vol_high_risk_delta:     float = +1.5
    vol_moderate_risk_delta: float = +0.5
    vol_low_risk_delta:      float = -1.0

    # ── Trend strength thresholds ─────────────────────────────────────────
    trend_strong_threshold:   float = 0.60
    trend_moderate_threshold: float = 0.35

    trend_strong_risk_delta:   float = -1.5
    trend_moderate_risk_delta: float =  0.0
    trend_weak_risk_delta:     float = +1.5

    # ── Global bias alignment ─────────────────────────────────────────────
    global_bias_neutral_band: float = 0.10
    """Bias values in (-0.10, +0.10) are treated as neutral."""

    global_aligned_risk_delta:  float = -1.0
    global_contrary_risk_delta: float = +1.5
    global_neutral_risk_delta:  float =  0.0

    # ── Compound divergence (low edge + high vol) ─────────────────────────
    divergence_edge_threshold: float = 0.08   # edge < 0.08 → uncertain
    divergence_vol_threshold:  float = 0.55   # vol  > 0.55 → elevated
    divergence_risk_delta:     float = +1.5

    # ── Direction neutrality band ─────────────────────────────────────────
    neutral_edge_threshold: float = 0.02
    """If |bull_prob - bear_prob| < this, direction is labelled NEUTRAL."""

    # ── Confidence label thresholds (point-based) ─────────────────────────
    confidence_high_threshold:   float = 3.0
    confidence_medium_threshold: float = 1.0
    """Points >= high → High; >= medium → Medium; else → Low."""
