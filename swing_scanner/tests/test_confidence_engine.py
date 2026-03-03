"""
tests/test_confidence_engine.py
================================
Unit tests for the Confidence & Risk Scoring Engine.

Run with:
    pytest swing_scanner/tests/test_confidence_engine.py -v
"""

from __future__ import annotations

import pytest

from swing_scanner.config.scoring_config import ScoringConfig
from swing_scanner.core.scoring_exceptions import ScoringValidationError
from swing_scanner.services.scoring.confidence_engine import (
    ConfidenceEngine,
    ConfidenceLevel,
    SignalDirection,
    SignalInput,
    ScoringResult,
    _score_probability_edge,
    _score_volatility_regime,
    _score_trend_alignment,
    _score_global_bias_alignment,
    _score_probability_divergence,
    _derive_direction,
    _derive_confidence,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def cfg() -> ScoringConfig:
    return ScoringConfig()


@pytest.fixture
def engine() -> ConfidenceEngine:
    return ConfidenceEngine()


def _make_signal(
    bullish_prob:     float = 0.70,
    bearish_prob:     float = 0.30,
    volatility_score: float = 0.30,
    trend_strength:   float = 0.65,
    global_bias:      float = 0.25,
    symbol:           str   = "TEST",
) -> SignalInput:
    return SignalInput(
        symbol           = symbol,
        bullish_prob     = bullish_prob,
        bearish_prob     = bearish_prob,
        volatility_score = volatility_score,
        trend_strength   = trend_strength,
        global_bias      = global_bias,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Validation tests
# ─────────────────────────────────────────────────────────────────────────────

class TestValidation:
    def test_valid_signal_does_not_raise(self, engine):
        engine.score(_make_signal())  # should not raise

    def test_bullish_prob_out_of_range(self, engine):
        with pytest.raises(ScoringValidationError):
            engine.score(_make_signal(bullish_prob=1.5, bearish_prob=-0.5))

    def test_probs_dont_sum_to_one(self, engine):
        with pytest.raises(ScoringValidationError):
            engine.score(_make_signal(bullish_prob=0.6, bearish_prob=0.6))

    def test_volatility_out_of_range(self, engine):
        with pytest.raises(ScoringValidationError):
            engine.score(_make_signal(volatility_score=1.5))

    def test_trend_out_of_range(self, engine):
        with pytest.raises(ScoringValidationError):
            engine.score(_make_signal(trend_strength=-0.1))

    def test_global_bias_out_of_range(self, engine):
        with pytest.raises(ScoringValidationError):
            engine.score(_make_signal(global_bias=1.5))

    def test_empty_symbol_raises(self, engine):
        with pytest.raises(ScoringValidationError):
            engine.score(_make_signal(symbol=""))

    def test_validation_error_contains_symbol(self, engine):
        with pytest.raises(ScoringValidationError) as exc_info:
            engine.score(_make_signal(symbol="BAD", volatility_score=99))
        assert "BAD" in str(exc_info.value)


# ─────────────────────────────────────────────────────────────────────────────
# Output structure tests
# ─────────────────────────────────────────────────────────────────────────────

class TestOutputStructure:
    def test_returns_scoring_result(self, engine):
        result = engine.score(_make_signal())
        assert isinstance(result, ScoringResult)

    def test_risk_score_in_range(self, engine):
        result = engine.score(_make_signal())
        assert 1 <= result.risk_score <= 10

    def test_confidence_level_valid(self, engine):
        result = engine.score(_make_signal())
        assert result.confidence_level in (
            ConfidenceLevel.LOW, ConfidenceLevel.MEDIUM, ConfidenceLevel.HIGH
        )

    def test_direction_valid(self, engine):
        result = engine.score(_make_signal())
        assert result.direction in (
            SignalDirection.BULLISH, SignalDirection.BEARISH, SignalDirection.NEUTRAL
        )

    def test_explanation_is_non_empty_string(self, engine):
        result = engine.score(_make_signal())
        assert isinstance(result.explanation, str)
        assert len(result.explanation) > 20

    def test_explanation_contains_symbol(self, engine):
        result = engine.score(_make_signal(symbol="RELIANCE"))
        assert "RELIANCE" in result.explanation

    def test_dimension_scores_populated(self, engine):
        result = engine.score(_make_signal())
        assert len(result.dimension_scores) == 5  # one per pipeline step

    def test_raw_risk_is_float(self, engine):
        result = engine.score(_make_signal())
        assert isinstance(result.raw_risk, float)

    def test_str_representation(self, engine):
        result = engine.score(_make_signal(symbol="TCS"))
        assert "TCS" in str(result)
        assert "risk=" in str(result)


# ─────────────────────────────────────────────────────────────────────────────
# Direction derivation tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDirectionDerivation:
    def test_bullish_signal(self, cfg):
        s = _make_signal(bullish_prob=0.75, bearish_prob=0.25)
        assert _derive_direction(s, cfg) == SignalDirection.BULLISH

    def test_bearish_signal(self, cfg):
        s = _make_signal(bullish_prob=0.30, bearish_prob=0.70)
        assert _derive_direction(s, cfg) == SignalDirection.BEARISH

    def test_neutral_signal(self, cfg):
        s = _make_signal(bullish_prob=0.501, bearish_prob=0.499)
        assert _derive_direction(s, cfg) == SignalDirection.NEUTRAL

    def test_exactly_50_50(self, cfg):
        s = _make_signal(bullish_prob=0.50, bearish_prob=0.50)
        assert _derive_direction(s, cfg) == SignalDirection.NEUTRAL


# ─────────────────────────────────────────────────────────────────────────────
# Probability edge scoring tests
# ─────────────────────────────────────────────────────────────────────────────

class TestProbabilityEdge:
    def test_strong_edge_reduces_risk(self, cfg):
        s = _make_signal(bullish_prob=0.75, bearish_prob=0.25)   # edge=0.25
        dim = _score_probability_edge(s, cfg)
        assert dim.risk_delta < 0

    def test_moderate_edge_small_reduction(self, cfg):
        s = _make_signal(bullish_prob=0.65, bearish_prob=0.35)   # edge=0.15
        dim = _score_probability_edge(s, cfg)
        assert dim.risk_delta < 0
        assert dim.risk_delta > cfg.prob_edge_high_risk_delta    # less reduction than strong

    def test_weak_edge_increases_risk(self, cfg):
        s = _make_signal(bullish_prob=0.53, bearish_prob=0.47)   # edge=0.03
        dim = _score_probability_edge(s, cfg)
        assert dim.risk_delta > 0

    def test_clause_non_empty(self, cfg):
        s = _make_signal()
        dim = _score_probability_edge(s, cfg)
        assert len(dim.clauses) >= 1
        assert len(dim.clauses[0]) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Volatility regime scoring tests
# ─────────────────────────────────────────────────────────────────────────────

class TestVolatilityRegime:
    def test_extreme_vol_high_risk(self, cfg):
        s = _make_signal(volatility_score=0.90)
        dim = _score_volatility_regime(s, cfg)
        assert dim.risk_delta == cfg.vol_extreme_risk_delta

    def test_high_vol_moderate_risk(self, cfg):
        s = _make_signal(volatility_score=0.65)
        dim = _score_volatility_regime(s, cfg)
        assert dim.risk_delta == cfg.vol_high_risk_delta

    def test_moderate_vol(self, cfg):
        s = _make_signal(volatility_score=0.45)
        dim = _score_volatility_regime(s, cfg)
        assert dim.risk_delta == cfg.vol_moderate_risk_delta

    def test_low_vol_reduces_risk(self, cfg):
        s = _make_signal(volatility_score=0.10)
        dim = _score_volatility_regime(s, cfg)
        assert dim.risk_delta == cfg.vol_low_risk_delta
        assert dim.risk_delta < 0

    def test_boundary_extreme(self, cfg):
        s = _make_signal(volatility_score=cfg.vol_extreme_threshold)
        dim = _score_volatility_regime(s, cfg)
        assert dim.risk_delta == cfg.vol_extreme_risk_delta


# ─────────────────────────────────────────────────────────────────────────────
# Trend alignment scoring tests
# ─────────────────────────────────────────────────────────────────────────────

class TestTrendAlignment:
    def test_strong_trend_reduces_risk(self, cfg):
        s = _make_signal(trend_strength=0.80)
        dim = _score_trend_alignment(s, cfg)
        assert dim.risk_delta < 0

    def test_moderate_trend_neutral(self, cfg):
        s = _make_signal(trend_strength=0.45)
        dim = _score_trend_alignment(s, cfg)
        assert dim.risk_delta == 0.0

    def test_weak_trend_increases_risk(self, cfg):
        s = _make_signal(trend_strength=0.20)
        dim = _score_trend_alignment(s, cfg)
        assert dim.risk_delta > 0


# ─────────────────────────────────────────────────────────────────────────────
# Global bias alignment tests
# ─────────────────────────────────────────────────────────────────────────────

class TestGlobalBiasAlignment:
    def test_bullish_signal_positive_bias_aligned(self, cfg):
        s = _make_signal(bullish_prob=0.70, bearish_prob=0.30, global_bias=0.40)
        dim = _score_global_bias_alignment(s, cfg)
        assert dim.risk_delta == cfg.global_aligned_risk_delta

    def test_bearish_signal_negative_bias_aligned(self, cfg):
        s = _make_signal(bullish_prob=0.30, bearish_prob=0.70, global_bias=-0.40)
        dim = _score_global_bias_alignment(s, cfg)
        assert dim.risk_delta == cfg.global_aligned_risk_delta

    def test_bullish_signal_negative_bias_contrary(self, cfg):
        s = _make_signal(bullish_prob=0.70, bearish_prob=0.30, global_bias=-0.40)
        dim = _score_global_bias_alignment(s, cfg)
        assert dim.risk_delta == cfg.global_contrary_risk_delta

    def test_bearish_signal_positive_bias_contrary(self, cfg):
        s = _make_signal(bullish_prob=0.30, bearish_prob=0.70, global_bias=0.40)
        dim = _score_global_bias_alignment(s, cfg)
        assert dim.risk_delta == cfg.global_contrary_risk_delta

    def test_neutral_bias_zero_delta(self, cfg):
        s = _make_signal(global_bias=0.05)
        dim = _score_global_bias_alignment(s, cfg)
        assert dim.risk_delta == cfg.global_neutral_risk_delta


# ─────────────────────────────────────────────────────────────────────────────
# Compound divergence tests
# ─────────────────────────────────────────────────────────────────────────────

class TestCompoundDivergence:
    def test_triggered_when_low_edge_high_vol(self, cfg):
        s = _make_signal(
            bullish_prob=0.54, bearish_prob=0.46,   # edge=0.04 < 0.08
            volatility_score=0.70,                   # > 0.55
        )
        dim = _score_probability_divergence(s, cfg)
        assert dim.risk_delta == cfg.divergence_risk_delta

    def test_not_triggered_strong_edge(self, cfg):
        s = _make_signal(
            bullish_prob=0.75, bearish_prob=0.25,   # edge=0.25 >= 0.08
            volatility_score=0.70,
        )
        dim = _score_probability_divergence(s, cfg)
        assert dim.risk_delta == 0.0

    def test_not_triggered_low_vol(self, cfg):
        s = _make_signal(
            bullish_prob=0.54, bearish_prob=0.46,
            volatility_score=0.20,                   # < 0.55
        )
        dim = _score_probability_divergence(s, cfg)
        assert dim.risk_delta == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end scenario tests
# ─────────────────────────────────────────────────────────────────────────────

class TestScenarios:
    """Named real-world scenarios to verify the engine behaves intuitively."""

    def test_ideal_bullish_signal(self, engine):
        """Strong edge + low vol + strong trend + positive macro → High conf, low risk."""
        result = engine.score(_make_signal(
            bullish_prob=0.80, bearish_prob=0.20,
            volatility_score=0.15,
            trend_strength=0.75,
            global_bias=0.50,
        ))
        assert result.confidence_level == ConfidenceLevel.HIGH
        assert result.risk_score <= 4
        assert result.direction == SignalDirection.BULLISH

    def test_ideal_bearish_signal(self, engine):
        """Strong bearish edge + low vol + strong trend + negative macro → High conf, low risk."""
        result = engine.score(_make_signal(
            bullish_prob=0.20, bearish_prob=0.80,
            volatility_score=0.15,
            trend_strength=0.75,
            global_bias=-0.50,
        ))
        assert result.confidence_level == ConfidenceLevel.HIGH
        assert result.risk_score <= 4
        assert result.direction == SignalDirection.BEARISH

    def test_worst_case_signal(self, engine):
        """Weak edge + extreme vol + no trend + contrary macro → Low conf, high risk."""
        result = engine.score(_make_signal(
            bullish_prob=0.52, bearish_prob=0.48,
            volatility_score=0.90,
            trend_strength=0.10,
            global_bias=-0.60,
        ))
        assert result.confidence_level == ConfidenceLevel.LOW
        assert result.risk_score >= 7

    def test_mixed_signal_medium_confidence(self, engine):
        """Moderate edge, moderate vol, weak trend → Medium confidence."""
        result = engine.score(_make_signal(
            bullish_prob=0.63, bearish_prob=0.37,
            volatility_score=0.50,
            trend_strength=0.30,
            global_bias=0.05,
        ))
        assert result.confidence_level in (ConfidenceLevel.MEDIUM, ConfidenceLevel.LOW)

    def test_risk_score_always_integer(self, engine):
        for bull in [0.51, 0.60, 0.70, 0.80, 0.90]:
            result = engine.score(_make_signal(bullish_prob=bull, bearish_prob=round(1-bull, 2)))
            assert isinstance(result.risk_score, int)
            assert 1 <= result.risk_score <= 10

    def test_explanation_mentions_all_key_factors(self, engine):
        result = engine.score(_make_signal(
            bullish_prob=0.75, bearish_prob=0.25,
            volatility_score=0.80,
            trend_strength=0.70,
            global_bias=0.40,
        ))
        expl = result.explanation.lower()
        assert "volatility" in expl
        assert "trend" in expl
        assert "probability" in expl or "edge" in expl

    def test_batch_scoring(self, engine):
        signals = [_make_signal(symbol=s) for s in ["A", "B", "C"]]
        results = engine.score_batch(signals)
        assert len(results) == 3
        assert all(isinstance(r, ScoringResult) for r in results)

    def test_batch_skips_invalid(self, engine):
        signals = [
            _make_signal(symbol="GOOD"),
            _make_signal(symbol="BAD", volatility_score=99),  # invalid
        ]
        results = engine.score_batch(signals)
        assert len(results) == 1
        assert results[0].symbol == "GOOD"


# ─────────────────────────────────────────────────────────────────────────────
# Config override tests
# ─────────────────────────────────────────────────────────────────────────────

class TestConfigOverride:
    def test_custom_base_risk_applied(self):
        cfg = ScoringConfig(base_risk=1.0)
        engine = ConfidenceEngine(config=cfg)
        result = engine.score(_make_signal(
            bullish_prob=0.51, bearish_prob=0.49,
            volatility_score=0.10,
            trend_strength=0.80,
            global_bias=0.50,
        ))
        # Low base risk + good factors → very low risk score
        assert result.risk_score <= 4

    def test_high_base_risk_raises_floor(self):
        cfg = ScoringConfig(base_risk=9.0)
        engine = ConfidenceEngine(config=cfg)
        result = engine.score(_make_signal(
            bullish_prob=0.80, bearish_prob=0.20,
            volatility_score=0.10,
            trend_strength=0.80,
            global_bias=0.50,
        ))
        # Even a strong signal can't fully overcome a 9.0 base
        assert result.risk_score >= 4
