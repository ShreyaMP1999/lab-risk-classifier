"""
FastAPI service that serves the trained diagnostic risk classifier.

Run locally with:
    uvicorn app.main:app --reload --port 8000

Then test with:
    curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @sample_request.json
"""

import json
import os
from contextlib import asynccontextmanager
from typing import List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, FiniteFloat

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")


@asynccontextmanager
async def lifespan(api: FastAPI):
    model = joblib.load(os.path.join(MODEL_DIR, "model.joblib"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    with open(os.path.join(MODEL_DIR, "feature_names.json"), encoding="utf-8") as f:
        feature_names = json.load(f)

    api.state.model = model
    api.state.scaler = scaler
    api.state.feature_names = feature_names
    try:
        yield
    finally:
        del api.state.model
        del api.state.scaler
        del api.state.feature_names


app = FastAPI(
    title="Diagnostic Risk Classifier API",
    description="Serves predictions from a model trained on the Breast Cancer Wisconsin (Diagnostic) dataset.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    features: List[FiniteFloat] = Field(
        ...,
        description="Feature vector in the exact order returned by GET /features",
        min_length=30,
        max_length=30,
    )


class PredictionResponse(BaseModel):
    prediction: str
    prediction_label: int
    probability_benign: float
    probability_malignant: float


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(
    _request: Request, exc: RequestValidationError
):
    # Return locations and messages without echoing measurements or non-finite floats.
    errors = [
        {key: error[key] for key in ("loc", "msg", "type")}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/")
def root():
    return {"status": "ok", "message": "Diagnostic Risk Classifier API is running"}


@app.get("/features")
def get_feature_names():
    """Return the exact feature order the model expects."""
    feature_names = app.state.feature_names
    return {"feature_names": feature_names, "count": len(feature_names)}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    feature_names = app.state.feature_names
    if len(request.features) != len(feature_names):
        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(feature_names)} features, got {len(request.features)}. "
            f"Call GET /features for the required order.",
        )

    X = np.array(request.features).reshape(1, -1)
    X_scaled = app.state.scaler.transform(X)

    proba = app.state.model.predict_proba(X_scaled)[0]
    pred = int(app.state.model.predict(X_scaled)[0])

    return PredictionResponse(
        prediction="benign" if pred == 1 else "malignant",
        prediction_label=pred,
        probability_malignant=round(float(proba[0]), 4),
        probability_benign=round(float(proba[1]), 4),
    )


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": hasattr(app.state, "model")}
