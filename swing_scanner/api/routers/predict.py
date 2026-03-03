"""
api/routers/predict.py
=======================
GET /predict/{stock} — full prediction for a single NSE stock.
"""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, status

from swing_scanner.api.dependencies.deps import get_prediction_service
from swing_scanner.api.models.schemas import PredictionResponse
from swing_scanner.api.services.prediction_service import PredictionService

router = APIRouter(prefix="/predict", tags=["Predict"])


@router.get(
    "/{stock}",
    response_model=PredictionResponse,
    summary="Get swing trade prediction for a single stock",
    description=(
        "Returns a full ML-powered swing trade prediction for the given NSE stock. "
        "Pass the ticker with or without the `.NS` suffix — e.g. `RELIANCE` or `RELIANCE.NS`."
    ),
)
async def predict(
    stock: Annotated[
        str,
        Path(
            description="NSE stock ticker, e.g. RELIANCE or RELIANCE.NS",
            example="RELIANCE",
            min_length=1,
            max_length=20,
        ),
    ],
    svc: Annotated[PredictionService, Depends(get_prediction_service)] = None,
) -> PredictionResponse:
    try:
        return svc.predict(stock)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        )
