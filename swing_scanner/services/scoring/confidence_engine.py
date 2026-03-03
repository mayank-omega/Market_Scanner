"""
services/scoring/confidence_engine.py
======================================
ConfidenceEngine — hybrid rule-based + probability-based confidence
and risk scoring for NSE swing trade signals.

Design philosophy
-----------------
* **No magic numbers in logic** — every threshold lives in ``ScoringConfig``
  so the engine is tunable without touching business logic.
* **Additive scoring** — each dimension (probability edge, trend alignment,
  volatility regime, global bias) contributes independently scored points
  to a raw risk tally.  Final labels are derived from well-defined bands.
* **Transparent reasoning** — every decision that affects the score emits a
  human-readable clause; the explanation string is built from these clauses
  so operators can audit any signal.
* **Strict typing** — all public surfaces use dataclasses; no raw dicts.
* **Extendable** — add a new scoring dimension by implementing
  ``_score_<dimension>`` and registering it in ``_SCORING_PIPELINE``.

Usage::

    from swing_scanner.services.scoring.confidence_engine import (
        ConfidenceEngine, SignalInput, ScoringResult,
    )
    from swing_scanner.config.scoring_config import ScoringConfig

    engine = ConfidenceEngine()                       # default config
    result = engine.score(
        SignalInput(
            symbol            = "RELIANCE",
            bullish_prob      = 0.72,
            bearish_prob      = 0.28,
            volatility_score  = 0.65,
            trend_strength    = 0.58,
            global_bias       = 0.30,
        )
    )
    print(result.confidence_level)   # "High"
    print(result.risk_score)         # 3
    print(result.explanation)        # full reasoning string
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional, Tuple

from swing_scanner.config.scoring_config import ScoringConfig
from swing_scanner.core.scoring_exceptions import ScoringValidationError
from swing_scanner.utils.logger import get_logger

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Public enumerations
# ─────────────────────────────────────────────────────────────────────────────

class ConfidenceLevel(str, Enum):
    LOW    = "Low"
    MEDIUM = "Medium"
    HIGH   = "High"


class SignalDirection(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


# ─────────────────────────────────────────────────────────────────────────────
# Input / Output dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SignalInput:
    """All inputs required to score a single trade signal.

    Parameters
    ----------
    symbol:
        NSE ticker string (used only for logging / explanation labelling).
    bullish_prob:
        Bullish probability in [0, 1] from the ML predictor.
    bearish_prob:
        Bearish probability in [0, 1] from the ML predictor.
        Must satisfy ``abs(bullish_prob + bearish_prob - 1.0) < 1e-4``.
    volatility_score:
        Normalised volatility score in [0, 1].
        0 = calm market, 1 = extreme volatility.
        Produced by ``FeatureBuilder`` as ``{symbol}_volatility_score``.
    trend_strength:
        Normalised trend strength score in [0, 1].
        0 = no trend / choppy, 1 = strong directional trend.
        Produced by ``FeatureBuilder`` as ``{symbol}_trend_strength``.
    global_bias:
        Global market bias score in [-1, 1].
        Positive = risk-on / bullish macro, negative = risk-off / bearish macro.
        Produced by ``FeatureBuilder`` as ``global_market_bias``.
    """

    symbol:           str
    bullish_prob:     float
    bearish_prob:     float
    volatility_score: float
    trend_strength:   float
    global_bias:      float


@dataclass
class _DimensionScore:
    """Internal scoring result for a single dimension."""
    name:        str          # human label e.g. "Probability Edge"
    risk_delta:  float        # contribution to raw risk score (positive = more risk)
    clauses:     List[str]    # reasoning sentences for this dimension


@dataclass(frozen=True)
class ScoringResult:
    """Complete output from ``ConfidenceEngine.score()``.

    Attributes
    ----------
    symbol:
        Input ticker.
    direction:
        Dominant predicted direction (BULLISH / BEARISH / NEUTRAL).
    confidence_level:
        Categorical confidence label (Low / Medium / High).
    risk_score:
        Integer risk score in [1, 10].  1 = lowest risk, 10 = highest risk.
    raw_risk:
        Continuous pre-clamped risk score before integer rounding.
        Exposed for debugging and downstream use.
    explanation:
        Multi-sentence string describing every factor that drove the score.
    dimension_scores:
        Per-dimension breakdown for transparency / dashboard display.
    """

    symbol:            str
    direction:         SignalDirection
    confidence_level:  ConfidenceLevel
    risk_score:        int
    raw_risk:          float
    explanation:       str
    dimension_scores:  List[_DimensionScore] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"ScoringResult({self.symbol}: {self.direction.value} | "
            f"confidence={self.confidence_level.value} | "
            f"risk={self.risk_score}/10)"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Engine
# ─────────────────────────────────────────────────────────────────────────────

class ConfidenceEngine:
    """Score a swing trade signal on confidence and risk.

    The engine applies a pipeline of independent scoring dimensions.
    Each dimension returns a ``_DimensionScore`` containing:
      * a ``risk_delta`` — its additive contribution to the raw risk total
      * ``clauses``      — human-readable reasoning sentences

    Raw risk is the sum of all deltas, clamped to ``[RAW_MIN, RAW_MAX]``
    and then linearly mapped to the integer ``[1, 10]`` risk scale.

    Confidence is derived from the probability edge, trend alignment, and
    whether macro bias agrees with the predicted direction.

    Parameters
    ----------
    config:
        ``ScoringConfig`` instance.  Defaults to ``ScoringConfig()`` if
        not supplied.
    """

    # Raw risk bounds before normalisation to [1, 10]
    _RAW_MIN: float = 0.0
    _RAW_MAX: float = 10.0

    def __init__(self, config: Optional[ScoringConfig] = None) -> None:
        self._cfg = config or ScoringConfig()

        # Ordered pipeline of scoring functions.
        # Each callable receives (input, config) and returns _DimensionScore.
        self._pipeline: List[
            Callable[[SignalInput, ScoringConfig], _DimensionScore]
        ] = [
            _score_probability_edge,
            _score_volatility_regime,
            _score_trend_alignment,
            _score_global_bias_alignment,
            _score_probability_divergence,
        ]

    # ── Public API ─────────────────────────────────────────────────────────

    def score(self, signal: SignalInput) -> ScoringResult:
        """Score a single trade signal.

        Parameters
        ----------
        signal:
            ``SignalInput`` populated with ML outputs and feature scores.

        Returns
        -------
        ScoringResult

        Raises
        ------
        ScoringValidationError
            If ``signal`` contains out-of-range or logically inconsistent values.
        """
        self._validate(signal)

        dimension_scores: List[_DimensionScore] = []
        raw_risk: float = self._cfg.base_risk

        for fn in self._pipeline:
            dim = fn(signal, self._cfg)
            dimension_scores.append(dim)
            raw_risk += dim.risk_delta
            logger.debug(
                "[%s] dimension=%s  delta=%.3f  running_risk=%.3f",
                signal.symbol, dim.name, dim.risk_delta, raw_risk,
            )

        raw_risk = max(self._RAW_MIN, min(self._RAW_MAX, raw_risk))
        risk_score = max(1, min(10, round(raw_risk)))

        direction     = _derive_direction(signal, self._cfg)
        confidence    = _derive_confidence(signal, dimension_scores, self._cfg)
        explanation   = _build_explanation(signal, direction, confidence,
                                           risk_score, dimension_scores)

        result = ScoringResult(
            symbol           = signal.symbol,
            direction        = direction,
            confidence_level = confidence,
            risk_score       = risk_score,
            raw_risk         = round(raw_risk, 4),
            explanation      = explanation,
            dimension_scores = dimension_scores,
        )
        logger.info("[%s] %s", signal.symbol, result)
        return result

    def score_batch(
        self, signals: List[SignalInput]
    ) -> List[ScoringResult]:
        """Score multiple signals.  Failed signals are logged and skipped."""
        results: List[ScoringResult] = []
        for sig in signals:
            try:
                results.append(self.score(sig))
            except ScoringValidationError as exc:
                logger.error("Validation error for %s: %s", sig.symbol, exc)
            except Exception as exc:  # noqa: BLE001
                logger.error("Unexpected error scoring %s: %s", sig.symbol, exc)
        return results

    # ── Validation ─────────────────────────────────────────────────────────

    @staticmethod
    def _validate(signal: SignalInput) -> None:
        errors: List[str] = []

        if not (0.0 <= signal.bullish_prob <= 1.0):
            errors.append(f"bullish_prob={signal.bullish_prob} not in [0, 1]")
        if not (0.0 <= signal.bearish_prob <= 1.0):
            errors.append(f"bearish_prob={signal.bearish_prob} not in [0, 1]")
        if abs(signal.bullish_prob + signal.bearish_prob - 1.0) > 1e-4:
            errors.append(
                f"bullish_prob + bearish_prob = "
                f"{signal.bullish_prob + signal.bearish_prob:.6f} ≠ 1.0"
            )
        if not (0.0 <= signal.volatility_score <= 1.0):
            errors.append(f"volatility_score={signal.volatility_score} not in [0, 1]")
        if not (0.0 <= signal.trend_strength <= 1.0):
            errors.append(f"trend_strength={signal.trend_strength} not in [0, 1]")
        if not (-1.0 <= signal.global_bias <= 1.0):
            errors.append(f"global_bias={signal.global_bias} not in [-1, 1]")
        if not signal.symbol:
            errors.append("symbol must not be empty")

        if errors:
            raise ScoringValidationError(signal.symbol, errors)


# ─────────────────────────────────────────────────────────────────────────────
# Scoring dimension functions
# ─────────────────────────────────────────────────────────────────────────────

def _score_probability_edge(
    s: SignalInput, cfg: ScoringConfig
) -> _DimensionScore:
    """Score the raw ML probability edge.

    A strong edge (dominant probability far from 0.5) reduces risk.
    A weak edge (probabilities near 0.5) significantly increases risk.
    """
    dominant = max(s.bullish_prob, s.bearish_prob)
    edge     = dominant - 0.5          # in [0, 0.5]
    clauses: List[str] = []

    if edge >= cfg.prob_edge_high:
        delta = cfg.prob_edge_high_risk_delta       # large risk reduction
        clauses.append(
            f"Strong probability edge of {dominant:.1%} provides high conviction "
            f"({'bullish' if s.bullish_prob > s.bearish_prob else 'bearish'} dominant)."
        )
    elif edge >= cfg.prob_edge_medium:
        delta = cfg.prob_edge_medium_risk_delta
        clauses.append(
            f"Moderate probability edge of {dominant:.1%} — signal has reasonable "
            f"but not decisive conviction."
        )
    else:
        delta = cfg.prob_edge_low_risk_delta        # risk penalty
        clauses.append(
            f"Weak probability edge of {dominant:.1%} (near 50/50) — low conviction "
            f"signal; model uncertainty is high."
        )

    return _DimensionScore(
        name       = "Probability Edge",
        risk_delta = delta,
        clauses    = clauses,
    )


def _score_volatility_regime(
    s: SignalInput, cfg: ScoringConfig
) -> _DimensionScore:
    """Score the volatility environment.

    High volatility widens stop-loss requirements and increases the chance
    of being stopped out before the 3-day target materialises.
    """
    v = s.volatility_score
    clauses: List[str] = []

    if v >= cfg.vol_extreme_threshold:
        delta = cfg.vol_extreme_risk_delta
        clauses.append(
            f"Extreme volatility (score={v:.2f}) — wide intraday swings make "
            f"position sizing difficult and stop-loss placement unreliable."
        )
    elif v >= cfg.vol_high_threshold:
        delta = cfg.vol_high_risk_delta
        clauses.append(
            f"Elevated volatility (score={v:.2f}) — above-average daily ranges "
            f"increase risk of whipsaw before the swing completes."
        )
    elif v >= cfg.vol_moderate_threshold:
        delta = cfg.vol_moderate_risk_delta
        clauses.append(
            f"Moderate volatility (score={v:.2f}) — market conditions are "
            f"acceptable for swing entry."
        )
    else:
        delta = cfg.vol_low_risk_delta
        clauses.append(
            f"Low volatility (score={v:.2f}) — calm conditions favour a clean "
            f"directional swing."
        )

    return _DimensionScore(
        name       = "Volatility Regime",
        risk_delta = delta,
        clauses    = clauses,
    )


def _score_trend_alignment(
    s: SignalInput, cfg: ScoringConfig
) -> _DimensionScore:
    """Score whether a clear trend supports the signal direction.

    Trading with the trend reduces mean-reversion risk.
    A choppy, trendless market increases the probability of a failed swing.
    """
    t = s.trend_strength
    dominant_is_bull = s.bullish_prob >= s.bearish_prob
    clauses: List[str] = []

    if t >= cfg.trend_strong_threshold:
        delta = cfg.trend_strong_risk_delta
        clauses.append(
            f"Strong trend (score={t:.2f}) aligns with the "
            f"{'bullish' if dominant_is_bull else 'bearish'} signal — "
            f"momentum supports the predicted direction."
        )
    elif t >= cfg.trend_moderate_threshold:
        delta = cfg.trend_moderate_risk_delta
        clauses.append(
            f"Moderate trend (score={t:.2f}) — partial directional support; "
            f"watch for consolidation risk."
        )
    else:
        delta = cfg.trend_weak_risk_delta
        clauses.append(
            f"Weak or absent trend (score={t:.2f}) — price action is choppy; "
            f"mean-reversion risk is elevated."
        )

    return _DimensionScore(
        name       = "Trend Alignment",
        risk_delta = delta,
        clauses    = clauses,
    )


def _score_global_bias_alignment(
    s: SignalInput, cfg: ScoringConfig
) -> _DimensionScore:
    """Score whether the macro environment agrees with the signal direction.

    A bullish signal backed by positive global bias (risk-on macro) is more
    likely to succeed.  A bullish signal against a risk-off macro headwind
    carries additional risk.
    """
    g = s.global_bias
    dominant_is_bull = s.bullish_prob >= s.bearish_prob
    bias_is_bull     = g > cfg.global_bias_neutral_band
    bias_is_bear     = g < -cfg.global_bias_neutral_band
    clauses: List[str] = []

    # Alignment
    if dominant_is_bull and bias_is_bull:
        delta = cfg.global_aligned_risk_delta
        clauses.append(
            f"Global macro bias is positive ({g:+.2f}) and aligns with the "
            f"bullish signal — macro tailwind supports the trade."
        )
    elif not dominant_is_bull and bias_is_bear:
        delta = cfg.global_aligned_risk_delta
        clauses.append(
            f"Global macro bias is negative ({g:+.2f}) and aligns with the "
            f"bearish signal — macro tailwind supports the trade."
        )
    # Contradiction
    elif dominant_is_bull and bias_is_bear:
        delta = cfg.global_contrary_risk_delta
        clauses.append(
            f"Global macro bias is negative ({g:+.2f}) — macro headwind "
            f"contradicts the bullish signal; risk of failed breakout is elevated."
        )
    elif not dominant_is_bull and bias_is_bull:
        delta = cfg.global_contrary_risk_delta
        clauses.append(
            f"Global macro bias is positive ({g:+.2f}) — macro tailwind "
            f"contradicts the bearish signal; risk of short-squeeze is elevated."
        )
    # Neutral
    else:
        delta = cfg.global_neutral_risk_delta
        clauses.append(
            f"Global macro bias is near-neutral ({g:+.2f}) — no significant "
            f"macro support or headwind for this signal."
        )

    return _DimensionScore(
        name       = "Global Bias Alignment",
        risk_delta = delta,
        clauses    = clauses,
    )


def _score_probability_divergence(
    s: SignalInput, cfg: ScoringConfig
) -> _DimensionScore:
    """Penalise signals where volatility is high AND probability edge is low.

    This compound rule catches the dangerous case where the model is uncertain
    *and* the market is volatile — a combination that frequently leads to
    large adverse moves against a position.
    """
    edge = max(s.bullish_prob, s.bearish_prob) - 0.5
    clauses: List[str] = []

    compound_risk = (
        edge < cfg.divergence_edge_threshold
        and s.volatility_score > cfg.divergence_vol_threshold
    )

    if compound_risk:
        delta = cfg.divergence_risk_delta
        clauses.append(
            f"Compound risk flag: low probability edge ({max(s.bullish_prob, s.bearish_prob):.1%}) "
            f"combined with elevated volatility ({s.volatility_score:.2f}) — "
            f"avoid or reduce position size significantly."
        )
    else:
        delta = 0.0
        clauses.append(
            "No compound divergence risk detected — probability edge and volatility "
            "are not simultaneously unfavourable."
        )

    return _DimensionScore(
        name       = "Compound Divergence",
        risk_delta = delta,
        clauses    = clauses,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Derived label helpers
# ─────────────────────────────────────────────────────────────────────────────

def _derive_direction(
    s: SignalInput, cfg: ScoringConfig
) -> SignalDirection:
    """Determine dominant direction from probabilities."""
    edge = abs(s.bullish_prob - s.bearish_prob)
    if edge < cfg.neutral_edge_threshold:
        return SignalDirection.NEUTRAL
    return SignalDirection.BULLISH if s.bullish_prob > s.bearish_prob else SignalDirection.BEARISH


def _derive_confidence(
    s: SignalInput,
    dimensions: List[_DimensionScore],
    cfg: ScoringConfig,
) -> ConfidenceLevel:
    """Derive confidence label from a weighted combination of signals.

    Confidence points are accumulated:
    +2  strong probability edge  (>= prob_edge_high)
    +1  moderate probability edge
    +1  strong trend
    +1  macro bias aligned
    -1  weak trend
    -1  macro bias contrary
    -2  compound divergence flag triggered

    High   >= cfg.confidence_high_threshold
    Medium >= cfg.confidence_medium_threshold
    Low    otherwise
    """
    points: float = 0.0

    # Probability edge contribution
    dominant = max(s.bullish_prob, s.bearish_prob)
    edge     = dominant - 0.5
    if edge >= cfg.prob_edge_high:
        points += 2.0
    elif edge >= cfg.prob_edge_medium:
        points += 1.0

    # Trend contribution
    if s.trend_strength >= cfg.trend_strong_threshold:
        points += 1.0
    elif s.trend_strength < cfg.trend_moderate_threshold:
        points -= 1.0

    # Global bias alignment
    g = s.global_bias
    dominant_is_bull = s.bullish_prob >= s.bearish_prob
    if (dominant_is_bull and g > cfg.global_bias_neutral_band) or \
       (not dominant_is_bull and g < -cfg.global_bias_neutral_band):
        points += 1.0
    elif (dominant_is_bull and g < -cfg.global_bias_neutral_band) or \
         (not dominant_is_bull and g > cfg.global_bias_neutral_band):
        points -= 1.0

    # Compound divergence penalty
    compound_dim = next(
        (d for d in dimensions if d.name == "Compound Divergence"), None
    )
    if compound_dim and compound_dim.risk_delta > 0:
        points -= 2.0

    if points >= cfg.confidence_high_threshold:
        return ConfidenceLevel.HIGH
    if points >= cfg.confidence_medium_threshold:
        return ConfidenceLevel.MEDIUM
    return ConfidenceLevel.LOW


def _build_explanation(
    s: SignalInput,
    direction: SignalDirection,
    confidence: ConfidenceLevel,
    risk_score: int,
    dimensions: List[_DimensionScore],
) -> str:
    """Assemble a multi-sentence explanation string from all dimension clauses."""
    header = (
        f"{s.symbol}: {direction.value} signal | "
        f"Confidence: {confidence.value} | "
        f"Risk: {risk_score}/10. "
    )
    body_parts: List[str] = []
    for dim in dimensions:
        for clause in dim.clauses:
            body_parts.append(clause)

    return header + " ".join(body_parts)
