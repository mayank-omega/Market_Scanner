"""
api/app.py
===========
FastAPI application factory.

Usage:
    # Run with uvicorn:
    uvicorn swing_scanner.api.app:create_app --factory --reload

    # Or via the CLI entry point:
    python run_api.py
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from swing_scanner.api.config import get_api_settings
from swing_scanner.api.middleware.logging_middleware import LoggingMiddleware
from swing_scanner.api.routers import health, predict, performance, scan


def create_app() -> FastAPI:
    """Build and return the configured FastAPI application."""
    settings = get_api_settings()

    # ── Configure logging ────────────────────────────────────────────────
    logging.basicConfig(
        level   = logging.INFO,
        format  = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    # ── Lifespan (startup / shutdown hooks) ─────────────────────────────
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Startup: pre-warm the model registry and data pipeline
        logging.getLogger(__name__).info(
            "Starting %s v%s", settings.title, settings.version
        )
        # Trigger singleton creation via dependency imports
        from swing_scanner.api.dependencies.deps import (
            _get_model_registry,
            _get_data_pipeline,
            _app_config,
        )
        _get_model_registry(settings)
        # Data pipeline is lazy — don't call the network at startup
        yield
        logging.getLogger(__name__).info("Shutting down %s", settings.title)

    # ── App ──────────────────────────────────────────────────────────────
    app = FastAPI(
        title       = settings.title,
        description = settings.description,
        version     = settings.version,
        docs_url    = "/docs",
        redoc_url   = "/redoc",
        lifespan    = lifespan,
    )

    # ── CORS ─────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins     = settings.cors_origins,
        allow_credentials = True,
        allow_methods     = ["*"],
        allow_headers     = ["*"],
    )

    # ── Request logging ───────────────────────────────────────────────────
    app.add_middleware(LoggingMiddleware)

    # ── Routers ───────────────────────────────────────────────────────────
    app.include_router(health.router)
    app.include_router(scan.router)
    app.include_router(predict.router)
    app.include_router(performance.router)

    # ── Root redirect ─────────────────────────────────────────────────────
    @app.get("/", include_in_schema=False)
    async def root():
        return JSONResponse({
            "service": settings.title,
            "version": settings.version,
            "docs":    "/docs",
            "health":  "/health",
        })

    return app


# Module-level app instance (used by uvicorn when not using --factory)
app = create_app()
