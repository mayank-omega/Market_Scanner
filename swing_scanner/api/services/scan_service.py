"""
api/services/scan_service.py
==============================
ScanService — runs predictions across the full symbol universe,
filters by minimum confidence, and returns a ranked list.

No ML training. No data fetching. Just orchestration.
"""
from __future__ import annotations

import logging
from datetime import date
from typing import List, Optional

from swing_scanner.api.config import APISettings
from swing_scanner.api.models.schemas import (
    ScanEntry,
    ScanResponse,
    SignalDirection,
    SortBy,
)
from swing_scanner.api.services.prediction_service import PredictionService
from swing_scanner.config.settings import AppConfig

logger = logging.getLogger(__name__)


class ScanService:
    """
    Scans the configured NSE universe and returns ranked signals.

    Parameters
    ----------
    prediction_service : PredictionService
    settings           : APISettings
    config             : AppConfig
    """

    def __init__(
        self,
        prediction_service: PredictionService,
        settings:           APISettings,
        config:             AppConfig,
    ) -> None:
        self._pred    = prediction_service
        self._settings = settings
        self._cfg     = config

    def scan(
        self,
        top_n:          int   = 10,
        min_confidence: float = 0.55,
        sort_by:        SortBy = SortBy.CONFIDENCE,
        direction:      Optional[SignalDirection] = None,
    ) -> ScanResponse:
        """
        Run predictions for all symbols and return top-N signals.

        Parameters
        ----------
        top_n           : Maximum number of results to return.
        min_confidence  : Only include signals above this threshold.
        sort_by         : Ranking criterion.
        direction       : Optional filter — BULLISH / BEARISH / NEUTRAL.
        """
        symbols = self._cfg.symbols.NSE_EQUITIES
        entries: List[ScanEntry] = []

        logger.info(
            "ScanService: scanning %d symbols (min_conf=%.2f, top_n=%d)",
            len(symbols), min_confidence, top_n,
        )

        for symbol in symbols:
            try:
                pred = self._pred.predict(symbol)

                # Filter by min confidence
                if pred.confidence_score < min_confidence:
                    continue

                # Filter by direction if specified
                if direction is not None and pred.direction != direction:
                    continue

                entries.append(ScanEntry(
                    rank                = 0,   # assigned after sorting
                    symbol              = pred.symbol,
                    direction           = pred.direction,
                    bullish_probability = pred.bullish_probability,
                    confidence_level    = pred.confidence_level,
                    confidence_score    = pred.confidence_score,
                    risk_score          = pred.risk_score,
                    expected_move_pct   = pred.expected_move_pct,
                    current_price       = pred.current_price,
                    trend_strength      = pred.technicals.trend_strength,
                    volume_spike        = pred.technicals.volume_spike,
                    rsi_14              = pred.technicals.rsi_14,
                ))

            except Exception as exc:
                logger.warning("ScanService: prediction failed for %s: %s", symbol, exc)

        # Sort
        entries = _sort_entries(entries, sort_by)

        # Apply top_n cap
        entries = entries[:min(top_n, self._settings.max_top_n)]

        # Assign ranks
        for i, e in enumerate(entries, start=1):
            e.rank = i

        logger.info("ScanService: returning %d signals", len(entries))

        return ScanResponse(
            as_of_date      = date.today(),
            total_scanned   = len(symbols),
            total_signals   = len(entries),
            results         = entries,
            sort_by         = sort_by,
            min_confidence  = min_confidence,
        )


def _sort_entries(entries: List[ScanEntry], sort_by: SortBy) -> List[ScanEntry]:
    if sort_by == SortBy.CONFIDENCE:
        return sorted(entries, key=lambda e: e.confidence_score, reverse=True)
    if sort_by == SortBy.EXPECTED_MOVE:
        return sorted(entries, key=lambda e: abs(e.expected_move_pct), reverse=True)
    if sort_by == SortBy.RISK_SCORE:
        return sorted(entries, key=lambda e: e.risk_score)
    if sort_by == SortBy.SYMBOL:
        return sorted(entries, key=lambda e: e.symbol)
    return entries
