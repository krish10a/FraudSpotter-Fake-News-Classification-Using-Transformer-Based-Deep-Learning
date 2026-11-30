"""
Integration tests for /explain/{method} endpoint.
"""

from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_explain_integrated_gradients():
    payload = {
        "title": "Shocking conspiracy claims unverified allegations against election officials",
        "body": "Viral social media posts claim fraud without verified factual evidence.",
        "top_k": 5,
    }
    response = client.post("/explain/integrated_gradients", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["explanation_method"] == "integrated_gradients"
    assert "headline_attributions" in data
    assert "body_attributions" in data
    assert "top_fake_pushing_tokens" in data
    assert "top_real_pushing_tokens" in data
    assert data["explanation_latency_ms"] > 0


def test_explain_invalid_method():
    payload = {"title": "Test Title", "body": "Test Body"}
    response = client.post("/explain/invalid_method_xyz", json=payload)
    assert response.status_code in [400, 500]


def test_explain_empty_inputs_rejected():
    payload = {"title": "", "body": ""}
    response = client.post("/explain/integrated_gradients", json=payload)
    assert response.status_code == 422


def test_explain_classical_weights_and_global():
    payload = {
        "title": "SHOCKING: Leaked Memo Exposes Conspiracy",
        "body": "Unbelievable secret documents reveal what mainstream media hides from citizens today.",
        "top_k": 5,
        "model_id": "logistic_word_char",
    }
    res = client.post("/explain/classical_weights", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["explanation_method"] == "classical_weights"
    assert data["model_key"] == "logistic_word_char"
    assert len(data["body_attributions"]) > 5  # Full body preserved, not chopped to top_k
    assert data["decision"] in ["LIKELY_REAL", "LIKELY_FAKE", "NEEDS_REVIEW"]

    res_global = client.get("/explain/global/logistic_word_char?top_k=10")
    assert res_global.status_code == 200
    g_data = res_global.json()
    assert len(g_data["top_predictive_fake"]) == 10
    assert len(g_data["top_predictive_real"]) == 10
    # Positive coefficients push toward FAKE (Class 1), negative toward REAL (Class 0)
    assert g_data["top_predictive_fake"][0]["weight"] > 0
    assert g_data["top_predictive_real"][0]["weight"] < 0
