# REST API Documentation — FraudSpotter

## 1. Overview & Base URL

The FraudSpotter REST API is built on **FastAPI** with asynchronous request handling, strict **Pydantic v2** validation, and automatic OpenAPI documentation generation.

- **Default Local Base URL**: `http://127.0.0.1:8000`
- **Interactive Swagger UI**: `http://127.0.0.1:8000/docs`
- **ReDoc Documentation**: `http://127.0.0.1:8000/redoc`

---

## 2. API Endpoints Reference

### 2.1 Health Check
- **Route**: `GET /health`
- **Description**: Verifies service responsiveness, active ONNX runtime, and memory status.
- **Response `200 OK`**:
```json
{
  "status": "healthy",
  "active_runtime": "onnx_int8",
  "model_name": "distilbert-base-uncased",
  "sequence_length": 256,
  "memory_rss_mb": 184.2,
  "timestamp_utc": "2026-11-03T06:20:00Z"
}
```

---

### 2.2 Model Metadata
- **Route**: `GET /model/info`
- **Description**: Returns architectural specifications, calibration constants, and decision boundaries.
- **Response `200 OK`**:
```json
{
  "architecture": "DistilBERT",
  "base_model": "distilbert-base-uncased",
  "parameters": 66362882,
  "sequence_length": 256,
  "active_runtime": "onnx_int8",
  "fallback_runtime": "onnx_fp32",
  "decision_threshold": 0.50,
  "uncertainty_range": [0.45, 0.55],
  "temperature": 1.2715,
  "ece": 0.0048,
  "brier_score": 0.0063
}
```

---

### 2.3 Single Article Classification
- **Route**: `POST /predict`
- **Description**: Classifies an article in real-time using calibrated ONNX INT8 inference.
- **Request Body**:
```json
{
  "title": "Senate Approves Broad Bipartisan Infrastructure Legislation",
  "body": "WASHINGTON — The Senate on Thursday easily passed wide-ranging legislation..."
}
```
- **Constraints**:
  - `title`: String, 1–1,000 characters.
  - `body`: Optional String, up to 20,000 characters.
- **Response `200 OK`**:
```json
{
  "predicted_label": 0,
  "predicted_class": "REAL",
  "decision": "LIKELY_REAL",
  "fake_probability": 0.0042,
  "real_probability": 0.9958,
  "confidence_margin": 0.9916,
  "inference_latency_ms": 52.4,
  "runtime_used": "onnx_int8",
  "disclaimer": "FraudSpotter analyzes linguistic and stylistic patterns. It does not verify real-world factual claims."
}
```

---

### 2.4 Batch Classification
- **Route**: `POST /predict/batch`
- **Description**: Efficiently classifies a list of articles (up to 100 per call).
- **Request Body**:
```json
{
  "articles": [
    {"title": "Headline 1", "body": "Body text 1..."},
    {"title": "Headline 2", "body": "Body text 2..."}
  ]
}
```
- **Response `200 OK`**:
```json
{
  "total_articles": 2,
  "total_batch_latency_ms": 112.8,
  "articles_per_second": 17.7,
  "runtime_used": "onnx_int8",
  "predictions": [
    {
      "article_index": 0,
      "predicted_label": 1,
      "predicted_class": "FAKE",
      "decision": "LIKELY_FAKE",
      "fake_probability": 0.9841,
      "real_probability": 0.0159
    },
    {
      "article_index": 1,
      "predicted_label": 0,
      "predicted_class": "REAL",
      "decision": "LIKELY_REAL",
      "fake_probability": 0.0125,
      "real_probability": 0.9875
    }
  ]
}
```

---

### 2.5 Explainability & Token Attributions
- **Route**: `POST /explain/{method}`
- **Path Parameters**:
  - `method`: `integrated_gradients` | `lime` | `both`
- **Request Body**:
```json
{
  "title": "Shocking Leaked Memo Reveals Worldwide Conspiracy",
  "body": "Unbelievable claims surfaced today regarding secret ballots...",
  "top_k": 5
}
```
- **Response `200 OK`**:
```json
{
  "explanation_method": "integrated_gradients",
  "explanation_latency_ms": 4521.8,
  "headline_attributions": [
    {"token": "Shocking", "attribution": 0.412, "influence_direction": "Pushes toward FAKE (+)"},
    {"token": "Leaked", "attribution": 0.305, "influence_direction": "Pushes toward FAKE (+)"}
  ],
  "body_attributions": [
    {"token": "Unbelievable", "attribution": 0.288, "influence_direction": "Pushes toward FAKE (+)"}
  ],
  "top_fake_pushing_tokens": [
    {"token": "Shocking", "attribution": 0.412},
    {"token": "Leaked", "attribution": 0.305}
  ],
  "top_real_pushing_tokens": [
    {"token": "today", "attribution": -0.045}
  ]
}
```

---

## 3. Error Codes & Handling

| HTTP Code | Error Type | Cause / Remedy |
|---|---|---|
| `400 Bad Request` | `BadRequest` | Unsupported explanation method or invalid parameter syntax. |
| `422 Unprocessable Entity` | `ValidationError` | Empty inputs, body exceeds 20,000 characters, or batch exceeds 100. |
| `500 Internal Server Error` | `InternalServerError` | Uncaught processing exception or numerical failure. |
| `503 Service Unavailable` | `ModelNotLoadedException` | Model files missing or unreadable on disk. |

