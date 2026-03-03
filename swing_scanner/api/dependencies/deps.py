"""
api/dependencies/deps.py
========================
FastAPI dependency functions — injected via Depends().

All heavy objects (model registry, data pipeline, config) are
created ONCE at startup and served from this module.
Routes never instantiate services directly.
"""
from __future__ import annotations

import logging
from typing import Annotated

from fastapi import Depends

from swing_scanner.api.config import APISettings, get_api_settings
from swing_scanner.api.services.model_registry import ModelRegistry
from swing_scanner.api.services.prediction_service import PredictionService
from swing_scanner.api.services.scan_service import ScanService
from swing_scanner.api.services.performance_service import PerformanceService
from swing_scanner.api.services.data_pipeline import DataPipeline
from swing_scanner.config.settings import AppConfig, app_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level singletons (created once when the module is first imported)
# ---------------------------------------------------------------------------
_app_config    = app_config
_model_registry: ModelRegistry | None = None
_data_pipeline:  DataPipeline  | None = None


def _get_model_registry(settings: APISettings) -> ModelRegistry:
    global _model_registry
    if _model_registry is None:
        _model_registry = ModelRegistry(model_dir=settings.model_dir)
        _model_registry.load_all()
    return _model_registry


def _get_data_pipeline(cfg: AppConfig) -> DataPipeline:
    global _data_pipeline
    if _data_pipeline is None:
        _data_pipeline = DataPipeline(config=cfg)
    return _data_pipeline


# ---------------------------------------------------------------------------
# FastAPI dependency callables
# ---------------------------------------------------------------------------

def get_settings() -> APISettings:
    """Inject API settings."""
    return get_api_settings()


def get_app_config() -> AppConfig:
    """Inject application config."""
    return _app_config


def get_model_registry(
    settings: Annotated[APISettings, Depends(get_settings)],
) -> ModelRegistry:
    """Inject the loaded model registry."""
    return _get_model_registry(settings)


def get_data_pipeline(
    cfg: Annotated[AppConfig, Depends(get_app_config)],
) -> DataPipeline:
    """Inject the data pipeline (ingestion + feature engineering)."""
    return _get_data_pipeline(cfg)


def get_prediction_service(
    registry: Annotated[ModelRegistry,  Depends(get_model_registry)],
    pipeline: Annotated[DataPipeline,   Depends(get_data_pipeline)],
    cfg:      Annotated[AppConfig,      Depends(get_app_config)],
) -> PredictionService:
    """Inject the prediction service (stateless — new instance per request)."""
    return PredictionService(registry=registry, pipeline=pipeline, config=cfg)


def get_scan_service(
    pred_svc: Annotated[PredictionService, Depends(get_prediction_service)],
    settings: Annotated[APISettings,       Depends(get_settings)],
    cfg:      Annotated[AppConfig,         Depends(get_app_config)],
) -> ScanService:
    """Inject the scan service."""
    return ScanService(
        prediction_service=pred_svc,
        settings=settings,
        config=cfg,
    )


def get_performance_service(
    settings: Annotated[APISettings, Depends(get_settings)],
) -> PerformanceService:
    """Inject the performance service."""
    return PerformanceService(settings=settings)
