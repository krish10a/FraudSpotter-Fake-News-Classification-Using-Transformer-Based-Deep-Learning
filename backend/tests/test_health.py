"""
Unit and integration tests for /health and /model/info endpoints.
"""

from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["project"] == "FraudSpotter"
    assert data["status"] == "online"
    assert "version" in data


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["healthy", "degraded"]
    assert "model_loaded" in data
    assert "selected_runtime" in data
    assert data["model_name"] == "distilbert_seq256"


def test_model_info_endpoint():
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert data["model_architecture"] == "distilbert/distilbert-base-uncased"
    assert data["sequence_length"] == 256
    assert data["temperature"] > 0.0
    assert data["decision_threshold"] == 0.50
    assert data["review_margin"] == 0.05
    assert data["model_size_mb"] > 0


def test_models_registry_endpoint():
    response = client.get("/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    keys = {m["runtime_key"] for m in data["models"]}
    assert {"onnx_int8", "linear_svm", "logistic_word_char", "naive_bayes"}.issubset(keys)
