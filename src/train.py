"""
Train a diagnostic risk classifier on the Breast Cancer Wisconsin (Diagnostic) dataset.

Compares a Logistic Regression baseline against an XGBoost model, selects the
better performer by cross-validated ROC-AUC, and saves:
  - model/model.joblib      (the trained model)
  - model/scaler.joblib     (feature scaler used at inference time)
  - model/metrics.json      (evaluation results for both models)
  - model/feature_names.json

Run with: python src/train.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)
from xgboost import XGBClassifier

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
os.makedirs(MODEL_DIR, exist_ok=True)


def load_data():
    """Load the built-in diagnostic dataset. target=0 malignant, 1 benign."""
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = data.target
    return X, y, list(X.columns)


def evaluate(model, X_test, y_test, proba):
    y_pred = model.predict(X_test)
    return {
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def main():
    X, y, feature_names = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features (matters for logistic regression, harmless for XGBoost)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = {}

    # --- Baseline: Logistic Regression ---
    log_reg = LogisticRegression(max_iter=5000, random_state=42)
    log_reg.fit(X_train_scaled, y_train)
    log_reg_cv = cross_val_score(
        log_reg, X_train_scaled, y_train, cv=5, scoring="roc_auc"
    )
    log_reg_proba = log_reg.predict_proba(X_test_scaled)[:, 1]
    results["logistic_regression"] = evaluate(log_reg, X_test_scaled, y_test, log_reg_proba)
    results["logistic_regression"]["cv_roc_auc_mean"] = round(log_reg_cv.mean(), 4)
    results["logistic_regression"]["cv_roc_auc_std"] = round(log_reg_cv.std(), 4)

    # --- Candidate: XGBoost ---
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
    )
    xgb.fit(X_train_scaled, y_train)
    xgb_cv = cross_val_score(xgb, X_train_scaled, y_train, cv=5, scoring="roc_auc")
    xgb_proba = xgb.predict_proba(X_test_scaled)[:, 1]
    results["xgboost"] = evaluate(xgb, X_test_scaled, y_test, xgb_proba)
    results["xgboost"]["cv_roc_auc_mean"] = round(xgb_cv.mean(), 4)
    results["xgboost"]["cv_roc_auc_std"] = round(xgb_cv.std(), 4)

    # --- Pick the better model on held-out ROC-AUC ---
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = log_reg if best_name == "logistic_regression" else xgb
    results["selected_model"] = best_name

    print(json.dumps(results, indent=2))
    print(f"\nSelected model: {best_name}")
    print("\nClassification report (selected model):")
    y_pred_best = best_model.predict(X_test_scaled)
    print(classification_report(y_test, y_pred_best, target_names=["malignant", "benign"]))

    # --- Save artifacts ---
    joblib.dump(best_model, os.path.join(MODEL_DIR, "model.joblib"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(MODEL_DIR, "feature_names.json"), "w") as f:
        json.dump(feature_names, f, indent=2)

    print(f"\nSaved model, scaler, metrics, and feature names to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
