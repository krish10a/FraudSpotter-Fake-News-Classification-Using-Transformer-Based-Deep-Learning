"""
Integration tests for /predict/batch endpoint.
"""

from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_batch_prediction_valid():
    payload = {
        "articles": [
            {
                "id": "doc1",
                "title": "Senate passes budget resolution",
                "body": "Lawmakers reached agreement late Monday night.",
            },
            {
                "id": "doc2",
                "title": "Aliens landed in Texas",
                "body": "Anonymous blog reports sensational claims with zero evidence.",
            },
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_articles"] == 2
    assert data["successful_predictions"] == 2
    assert len(data["results"]) == 2
    assert data["results"][0]["id"] == "doc1"
    assert data["results"][1]["id"] == "doc2"
    assert data["batch_latency_ms"] > 0


def test_batch_empty_list_rejected():
    payload = {"articles": []}
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 422


def test_batch_excessive_size_rejected():
    payload = {"articles": [{"title": f"Title {i}", "body": "Content"} for i in range(55)]}
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 422
