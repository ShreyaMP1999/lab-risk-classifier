import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


SAMPLE_REQUEST = Path(__file__).resolve().parents[1] / "sample_request.json"


class PredictionAPITests(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(TestClient(app))
        self.sample = json.loads(SAMPLE_REQUEST.read_text(encoding="utf-8"))

    def test_serves_artifacts_and_predicts_for_sample(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "healthy", "model_loaded": True})

        response = self.client.get("/features")
        self.assertEqual(response.status_code, 200)
        features = response.json()
        self.assertEqual(features["count"], len(self.sample["features"]))
        self.assertEqual(len(features["feature_names"]), features["count"])
        self.assertEqual(features["feature_names"][0], "mean radius")

        response = self.client.post("/predict", json=self.sample)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertIn(result["prediction_label"], (0, 1))
        self.assertEqual(
            result["prediction"], {0: "malignant", 1: "benign"}[result["prediction_label"]]
        )
        self.assertAlmostEqual(
            result["probability_benign"] + result["probability_malignant"], 1.0, places=4
        )

    def test_rejects_incomplete_feature_vector(self):
        response = self.client.post("/predict", json={"features": self.sample["features"][:-1]})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"][0]["loc"], ["body", "features"])

    def test_rejects_non_finite_features(self):
        for invalid in (float("nan"), float("inf"), float("-inf"), "NaN", "Infinity"):
            with self.subTest(invalid=invalid):
                self.sample["features"][3] = invalid
                response = self.client.post(
                    "/predict",
                    content=json.dumps(self.sample),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(response.status_code, 422)
                error = response.json()["detail"][0]
                self.assertEqual(error["loc"], ["body", "features", 3])
                self.assertEqual(error["type"], "finite_number")
