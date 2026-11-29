"""FastAPI service for Kochi Bakers' Guild Bread Sales Prediction (MP213).

Provides:
- GET /health: Health probe endpoint.
- POST /predict: Inference endpoint with strict Pydantic validation rules.
- Structured JSON logging to stdout for each prediction.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, status
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

# Setup structured JSON logging to stdout
logger = logging.getLogger("bakery_api")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)

# Model path resolution
DEFAULT_MODEL_PATH = Path("models/model.joblib")
_model: Any = None


def get_model_path() -> Path:
    env_path = os.getenv("MODEL_PATH")
    if env_path:
        return Path(env_path)
    if DEFAULT_MODEL_PATH.exists():
        return DEFAULT_MODEL_PATH
    # Look relative to repository root if launched from a subfolder
    alt_path = Path(__file__).resolve().parent.parent / "models" / "model.joblib"
    if alt_path.exists():
        return alt_path
    return DEFAULT_MODEL_PATH


def load_model() -> Any:
    global _model
    if _model is not None:
        return _model
    model_path = get_model_path()
    if model_path.exists():
        _model = joblib.load(model_path)
        logger.info(
            json.dumps({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": "model_loaded",
                "path": str(model_path),
            })
        )
    return _model


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Bakery Bread Sales Prediction API",
    description="Predicts loaves_sold for Kochi Bakers' Guild outlets",
    version="1.0",
    lifespan=lifespan,
)


class BreadPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    price_rs: float = Field(..., description="Price of a loaf in rupees")
    temp_c: float = Field(
        ...,
        ge=2.5,
        description="Maximum temperature in deg C (client rule: below 2.5 is rejected)",
    )
    footfall_index: float = Field(..., description="Street footfall index")
    competitor_shops: int = Field(..., ge=0, description="Bakeries within 500m")
    shelf_hours: float = Field(
        ...,
        le=25.0,
        description="Hours outlet was open (client rule: above 25 is rejected)",
    )
    orders_previous_day: float = Field(..., description="Loaves sold the day before")
    day_type: str = Field(..., description="Kind of day (weekday, weekend, festival)")
    outlet: str = Field(..., description="Outlet name (Station Road, Mall Road, College Gate)")


class BreadPredictionResponse(BaseModel):
    prediction: float = Field(..., description="Predicted loaves sold")
    status: str = Field(default="ok", description="Status string")


@app.get("/health")
def health() -> dict[str, Any]:
    model = load_model()
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "service": "mp213-api",
        "version": "1.0",
    }


@app.post(
    "/predict",
    response_model=BreadPredictionResponse,
    status_code=status.HTTP_200_OK,
)
def predict(request: BreadPredictionRequest) -> BreadPredictionResponse:
    model = load_model()
    if model is None:
        logger.error(
            json.dumps({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": "prediction_error",
                "error": "Model not loaded",
            })
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not available",
        )

    req_dict = request.model_dump()

    # Create 1-row DataFrame preserving the exact feature names and order
    feature_df = pd.DataFrame([req_dict])

    try:
        raw_pred = model.predict(feature_df)
        pred_value = round(float(raw_pred[0]), 4)
    except Exception as exc:
        logger.error(
            json.dumps({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": "prediction_exception",
                "error": str(exc),
                "request": req_dict,
            })
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {exc}",
        )

    # Structured JSON log per prediction to stdout
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "prediction",
        "request": req_dict,
        "prediction": pred_value,
        "status": "ok",
    }
    logger.info(json.dumps(log_entry))

    return BreadPredictionResponse(prediction=pred_value, status="ok")
