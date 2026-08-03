"""
Streamlit dashboard for the Diagnostic Risk Classifier.

Two tabs:
  1. Predict  - enter feature values (or load a sample) and get a live prediction
  2. Model Performance - view saved evaluation metrics for both trained models

Run with: streamlit run dashboard/streamlit_app.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")

st.set_page_config(page_title="Diagnostic Risk Classifier", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "model.joblib"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    with open(os.path.join(MODEL_DIR, "feature_names.json")) as f:
        feature_names = json.load(f)
    with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
        metrics = json.load(f)
    return model, scaler, feature_names, metrics


@st.cache_data
def load_reference_data():
    data = load_breast_cancer(as_frame=True)
    return data.data, data.target


model, scaler, feature_names, metrics = load_artifacts()
X_ref, y_ref = load_reference_data()

st.title("Diagnostic Risk Classifier")
st.caption(
    "Predicts malignant vs. benign from tumor measurement features "
    "(Breast Cancer Wisconsin Diagnostic dataset). Selected model: "
    f"**{metrics['selected_model'].replace('_', ' ').title()}**"
)

tab_predict, tab_performance = st.tabs(["Predict", "Model Performance"])

with tab_predict:
    st.subheader("Enter feature values")

    col_a, col_b = st.columns([1, 3])
    with col_a:
        use_sample = st.button("Load random sample from dataset")

    if "sample_idx" not in st.session_state:
        st.session_state.sample_idx = 0
    if use_sample:
        st.session_state.sample_idx = int(np.random.randint(0, len(X_ref)))

    sample_row = X_ref.iloc[st.session_state.sample_idx]
    true_label = "benign" if y_ref.iloc[st.session_state.sample_idx] == 1 else "malignant"
    st.caption(f"Loaded sample #{st.session_state.sample_idx} — true label: **{true_label}**")

    input_values = {}
    cols = st.columns(3)
    for i, feat in enumerate(feature_names):
        with cols[i % 3]:
            input_values[feat] = st.number_input(
                feat,
                value=float(sample_row[feat]),
                format="%.4f",
                key=f"input_{feat}",
            )

    if st.button("Predict", type="primary"):
        X = np.array([input_values[f] for f in feature_names]).reshape(1, -1)
        X_scaled = scaler.transform(X)
        proba = model.predict_proba(X_scaled)[0]
        pred = model.predict(X_scaled)[0]

        st.divider()
        result_col, chart_col = st.columns([1, 2])
        with result_col:
            label = "Benign" if pred == 1 else "Malignant"
            if pred == 1:
                st.success(f"Prediction: **{label}**")
            else:
                st.error(f"Prediction: **{label}**")
            st.metric("Probability benign", f"{proba[1]:.1%}")
            st.metric("Probability malignant", f"{proba[0]:.1%}")
        with chart_col:
            st.bar_chart(
                pd.DataFrame(
                    {"probability": [proba[0], proba[1]]}, index=["malignant", "benign"]
                )
            )

with tab_performance:
    st.subheader("Held-out test set metrics")

    model_names = [k for k in metrics.keys() if k != "selected_model"]
    metric_rows = []
    for name in model_names:
        m = metrics[name]
        metric_rows.append(
            {
                "model": name.replace("_", " ").title(),
                "ROC-AUC": m["roc_auc"],
                "F1": m["f1"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "CV ROC-AUC (mean)": m["cv_roc_auc_mean"],
            }
        )
    st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

    st.subheader("Confusion matrix — selected model")
    selected = metrics["selected_model"]
    cm = np.array(metrics[selected]["confusion_matrix"])
    cm_df = pd.DataFrame(
        cm, index=["Actual: malignant", "Actual: benign"], columns=["Pred: malignant", "Pred: benign"]
    )
    st.dataframe(cm_df, use_container_width=True)

    st.caption(
        "In a diagnostics context, false negatives (predicting benign when the tumor is "
        "malignant) are the costlier error, so recall on the malignant class matters "
        "more than raw accuracy."
    )
