# Diagnostic Risk Classifier

An end-to-end machine learning project: train a diagnostic classification model,
serve it as a REST API, deploy it to AWS, and monitor it through an interactive
dashboard.

The goal isn't just training a model in a notebook, it's showing the full path
from raw data to something a clinical or operational team could actually use.

## Problem

Given tumor measurements (radius, texture, smoothness, symmetry, and 26 other
features extracted from digitized images of breast tissue), predict whether
the tumor is **malignant** or **benign**. This uses the well-known
[Breast Cancer Wisconsin (Diagnostic)](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-wisconsin-diagnostic-dataset)
dataset (569 samples, 30 features), loaded directly from scikit-learn.

In a diagnostics setting, the two error types aren't equally costly. A false
negative (predicting benign when a tumor is malignant) is far more dangerous
than a false positive, so recall on the malignant class is weighted heavily
when comparing models, not just overall accuracy.

## Approach

1. **Baseline vs. candidate model.** Trained a Logistic Regression baseline
   and an XGBoost classifier, both on standardized features, evaluated with
   5-fold cross-validation and a held-out test set.
2. **Model selection by ROC-AUC**, since it's threshold-independent and gives
   a fair comparison between a linear and a tree-based model.
3. **Served the winning model** behind a FastAPI REST endpoint, containerized
   with Docker, deployable either to AWS Lambda (serverless, via Mangum) or
   AWS EC2.
4. **Built a Streamlit dashboard** on top of the same model for live
   predictions and for reviewing model performance, so this isn't just an API
   nobody can see into.

## Results

| Model | ROC-AUC (test) | F1 | Precision | Recall | CV ROC-AUC (mean ± std) |
|---|---|---|---|---|---|
| Logistic Regression | 0.995 | 0.986 | 0.986 | 0.986 | 0.994 ± 0.011 |
| XGBoost | 0.994 | 0.966 | 0.947 | 0.986 | 0.989 ± 0.020 |

**Selected model: Logistic Regression** — it edged out XGBoost on both test
ROC-AUC and cross-validated stability (lower variance across folds), and on a
dataset this size, a simpler linear model generalizes at least as well as a
more complex one. Full metrics and the confusion matrix are saved in
`model/metrics.json` after training.

## Project structure

```
lab-risk-classifier/
├── src/
│   └── train.py              # loads data, trains + compares models, saves artifacts
├── app/
│   ├── main.py                # FastAPI app (GET /features, POST /predict, GET /health)
│   └── lambda_handler.py      # AWS Lambda entry point (wraps the FastAPI app)
├── dashboard/
│   └── streamlit_app.py       # interactive prediction UI + model performance view
├── model/                     # trained model, scaler, metrics (created by train.py)
├── Dockerfile                 # container image for EC2 / general deployment
├── Dockerfile.lambda          # container image for AWS Lambda deployment
├── requirements.txt
└── sample_request.json        # example payload for testing /predict
```

## Running it locally

Use Python 3.11, which also matches both Docker images. The repository includes
trained artifacts so you can start the API and dashboard after installing the
dependencies.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 1. Run the API
uvicorn app.main:app --reload --port 8000

# 2. In another terminal, check readiness and send an example request
curl --fail http://localhost:8000/health
curl --fail -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @sample_request.json

# 3. In an activated environment, run the dashboard
streamlit run dashboard/streamlit_app.py
```

Run the API regression suite from the repository root with
`python -m unittest discover -s tests -v`.

To regenerate the artifacts in `model/`, run `python src/train.py`. Training
with XGBoost on macOS requires the OpenMP runtime (`brew install libomp`).

## Deploying to AWS

**Option A — Lambda (serverless):**
```bash
docker build -f Dockerfile.lambda -t risk-classifier-lambda .
# push the image to ECR, then point a Lambda function (container image type)
# at it, and put API Gateway or a Lambda Function URL in front of it.
```

**Option B — EC2 / general container hosting:**
```bash
docker build -t risk-classifier-api .
docker run -p 8000:8000 risk-classifier-api
```

## API reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check, confirms the model is loaded |
| `/features` | GET | Returns the 30 feature names in the exact order the model expects |
| `/predict` | POST | Takes a `features` array of 30 finite numbers and returns the prediction and probabilities |

Invalid requests return HTTP 422 with the location and reason for each
validation error.

Example response from `/predict`:
```json
{
  "prediction": "malignant",
  "prediction_label": 0,
  "probability_benign": 0.0,
  "probability_malignant": 1.0
}
```

## Notes

This project uses a public, well-known dataset for demonstration. It's built
to show an end-to-end ML workflow (data → model → API → deployment →
monitoring dashboard), not to be a production diagnostic tool.
