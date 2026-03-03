"""
api/routers/scan.py
====================
GET /scan — returns top swing trade signals across the NSE universe.
"""
from __future__ import annotations

from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from swing_scanner.api.dependencies.deps import get_scan_service
from swing_scanner.api.models.schemas import (
    ScanResponse,
    SignalDirection,
    SortBy,
)
from swing_scanner.api.services.scan_service import ScanService

router = APIRouter(prefix="/scan", tags=["Scan"])


@router.get(
    "",
    response_model=ScanResponse,
    summary="Scan NSE universe for swing trade signals",
    description=(
        "Runs the ML model across all configured NSE equities and returns "
        "the top signals ranked by confidence, expected move, or risk score."
    ),
)
async def scan(
    top_n: Annotated[int, Query(ge=1, le=50, description="Maximum results to return")] = 10,
    min_confidence: Annotated[float, Query(ge=0.0, le=1.0, description="Minimum confidence score")] = 0.55,
    sort_by: Annotated[SortBy, Query(description="Ranking criterion")] = SortBy.CONFIDENCE,
    direction: Annotated[Optional[SignalDirection], Query(description="Filter by signal direction")] = None,
    svc: Annotated[ScanService, Depends(get_scan_service)] = None,
) -> ScanResponse:
    try:
        return svc.scan(
            top_n=top_n,
            min_confidence=min_confidence,
            sort_by=sort_by,
            direction=direction,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Scan failed: {exc}",
        )
