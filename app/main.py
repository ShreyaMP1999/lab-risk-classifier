"""
FastAPI service that serves the trained diagnostic risk classifier.

Run locally with:
    uvicorn app.main:app --reload --port 8000

Then test with:
    curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @sample_request.json
"""

import json
import os
from typing import List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")

app = FastAPI(
    title="Diagnostic Risk Classifier API",
    description="Serves predictions from a model trained on the Breast Cancer Wisconsin (Diagnostic) dataset.",
    version="1.0.0",
)

_model = None
_scaler = None
_feature_names: List[str] = []


@app.on_event("startup")
def load_artifacts():
    global _model, _scaler, _feature_names
    _model = joblib.load(os.path.join(MODEL_DIR, "model.joblib"))
    _scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    with open(os.path.join(MODEL_DIR, "feature_names.json")) as f:
        _feature_names = json.load(f)


class PredictionRequest(BaseModel):
    features: List[float] = Field(
        ...,
        description="Feature vector in the exact order returned by GET /features",
        min_items=30,
        max_items=30,
    )


class PredictionResponse(BaseModel):
    prediction: str
    prediction_label: int
    probability_benign: float
    probability_malignant: float


@app.get("/")
def root():
    return {"status": "ok", "message": "Diagnostic Risk Classifier API is running"}


@app.get("/features")
def get_feature_names():
    """Return the exact feature order the model expects."""
    return {"feature_names": _feature_names, "count": len(_feature_names)}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if len(request.features) != len(_feature_names):
        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(_feature_names)} features, got {len(request.features)}. "
            f"Call GET /features for the required order.",
        )

    X = np.array(request.features).reshape(1, -1)
    X_scaled = _scaler.transform(X)

    proba = _model.predict_proba(X_scaled)[0]
    pred = int(_model.predict(X_scaled)[0])

    return PredictionResponse(
        prediction="benign" if pred == 1 else "malignant",
        prediction_label=pred,
        probability_malignant=round(float(proba[0]), 4),
        probability_benign=round(float(proba[1]), 4),
    )


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": _model is not None}
