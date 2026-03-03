"""
api/routers/health.py
======================
GET /health — liveness + readiness probe.
"""
from __future__ import annotations

import time
from typing import Annotated

from fastapi import APIRouter, Depends

from swing_scanner.api.config import APISettings
from swing_scanner.api.dependencies.deps import get_model_registry, get_settings
from swing_scanner.api.models.schemas import HealthResponse
from swing_scanner.api.services.model_registry import ModelRegistry

router = APIRouter(tags=["Health"])

_start_time = time.monotonic()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns server status, version, and whether models are loaded.",
)
async def health(
    settings:  Annotated[APISettings,    Depends(get_settings)],
    registry:  Annotated[ModelRegistry,  Depends(get_model_registry)],
) -> HealthResponse:
    return HealthResponse(
        status       = "ok",
        version      = settings.version,
        model_loaded = registry.is_loaded,
        uptime_secs  = round(time.monotonic() - _start_time, 1),
    )
