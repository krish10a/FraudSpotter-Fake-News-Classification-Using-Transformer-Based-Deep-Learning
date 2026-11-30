"""
Integration tests for /predict endpoint.
"""

from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_predict_valid_fake_headline():
    payload = {
        "title": "SHOCKING: Secret Government UFO Coverup Revealed In Leaked Documents!",
        "body": "Unbelievable leaked documents completely expose what officials have been hiding for decades.",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_label" in data
    assert data["predicted_label"] in [0, 1]
    assert data["predicted_class"] in ["REAL", "FAKE"]
    assert data["decision"] in ["LIKELY_REAL", "LIKELY_FAKE", "NEEDS_REVIEW"]
    assert 0.0 <= data["fake_probability"] <= 1.0
    assert 0.0 <= data["real_probability"] <= 1.0
    assert abs((data["fake_probability"] + data["real_probability"]) - 1.0) < 1e-4
    assert data["inference_latency_ms"] > 0


def test_predict_empty_inputs_validation():
    payload = {"title": "", "body": ""}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_only_headline_valid():
    payload = {"title": "Congress passes bipartisan infrastructure legislation today.", "body": ""}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class"] in ["REAL", "FAKE"]


def test_predict_body_too_long():
    payload = {"title": "Test Title", "body": "word " * 6000}  # ~30,000 characters > 20,000 limit
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_compare_all_four_models():
    payload = {
        "title": "Senate Approves Broad Bipartisan Bill to Advance Infrastructure",
        "body": "WASHINGTON — The Senate easily passed bipartisan water infrastructure legislation.",
    }
    response = client.post("/predict/compare", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_models"] == 4
    keys = {m["model_key"] for m in data["models"]}
    assert {"onnx_int8", "linear_svm", "logistic_word_char", "naive_bayes"}.issubset(keys)
    assert data["trained_consensus_class"] in ["REAL", "FAKE", "SPLIT"]
    # Classical models should strongly recognize the bipartisan Senate dispatch as REAL
    cls_map = {m["model_key"]: m for m in data["models"]}
    assert cls_map["logistic_word_char"]["predicted_class"] == "REAL"
    assert cls_map["linear_svm"]["predicted_class"] == "REAL"
