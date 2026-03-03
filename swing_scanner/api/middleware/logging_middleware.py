"""
api/middleware/logging_middleware.py
=====================================
Structured request/response logging middleware.
Logs method, path, status code, and duration for every request.
"""
from __future__ import annotations

import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger("swing_scanner.api.access")


class LoggingMiddleware(BaseHTTPMiddleware):
    """Log every request with duration and status code."""

    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = str(uuid.uuid4())[:8]
        start      = time.perf_counter()

        logger.info(
            "[%s] --> %s %s",
            request_id,
            request.method,
            request.url.path,
        )

        try:
            response = await call_next(request)
        except Exception as exc:
            logger.error("[%s] UNHANDLED EXCEPTION: %s", request_id, exc)
            raise

        duration_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "[%s] <-- %s %s | status=%d | %.1fms",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )

        # Attach request-id header for tracing
        response.headers["X-Request-ID"] = request_id
        return response
