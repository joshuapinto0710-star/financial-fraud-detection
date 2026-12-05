"""HTTP API for the saved Credit Card Fraud Detection model."""

from __future__ import annotations

import math
import sys
from numbers import Real
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_fraud_model.joblib"

# Ensure `src.predict` remains importable even when Uvicorn is launched from
# the api/ or another working directory.
project_root_string = str(PROJECT_ROOT)
if project_root_string not in sys.path:
    sys.path.insert(0, project_root_string)


class TransactionRequest(BaseModel):
    """One transaction with the model's 30 numeric input features."""

    model_config = ConfigDict(extra="forbid")

    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float

    @field_validator("*", mode="before")
    @classmethod
    def require_finite_numeric_values(cls, value: object) -> float:
        """Reject booleans, strings, and non-finite JSON numbers."""
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("Feature values must be numeric (booleans and strings are not accepted).")
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError("Feature values must be finite; NaN and infinity are not accepted.")
        return numeric_value


class PredictionResponse(BaseModel):
    """Prediction fields returned for one transaction."""

    prediction: Annotated[int, Field(ge=0, le=1)]
    label: str
    fraud_probability: Annotated[float, Field(ge=0.0, le=1.0)]
    threshold: Annotated[float, Field(ge=0.0, le=1.0)]


app = FastAPI(
    title="Credit Card Fraud Detection API",
    version="1.0.0",
    description="Predicts fraud likelihood for one transaction using the saved project model.",
)


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return safe, useful 422 details without echoing invalid input values."""
    del request
    details = [
        {
            "loc": list(error.get("loc", ())),
            "msg": error.get("msg", "Invalid request value."),
            "type": error.get("type", "value_error"),
        }
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": details})


@app.get("/")
def read_root() -> dict[str, str]:
    """Return the API name, version, and welcome message."""
    return {
        "message": "Welcome to the Credit Card Fraud Detection API.",
        "api_name": app.title,
        "version": app.version,
    }


@app.get("/health")
def health_check() -> dict[str, str | bool]:
    """Report API status and whether the saved model artifact is present."""
    model_available = MODEL_PATH.is_file()
    if not model_available:
        raise HTTPException(
            status_code=503,
            detail=f"Saved model artifact is unavailable at {MODEL_PATH}.",
        )
    return {"status": "ok", "model_available": True}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: TransactionRequest) -> dict[str, int | str | float]:
    """Validate a transaction and delegate inference to the shared predictor."""
    if not MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="Saved model artifact is unavailable; prediction cannot be made.",
        )

    try:
        # Import lazily so the API can start and its health route can report a
        # missing artifact instead of failing during application import.
        from src.predict import predict_transaction

        return predict_transaction(request.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Saved model artifact is unavailable.") from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=f"Prediction model could not be loaded: {exc}") from exc
