# System Architecture — FraudSpotter

## 1. Executive Architectural Overview

FraudSpotter is an end-to-end, production-grade misinformation detection platform engineered around three foundational pillars:
1. **Accurate & Robust Representation**: Transformer-based sequence classification utilizing `distilbert-base-uncased` fine-tuned on the deduplicated WELFake corpus.
2. **Transparent Explainability**: Local token attribution through Captum Integrated Gradients (axiomatic completeness) and Paired LIME perturbations.
3. **Optimized Low-Latency Serving**: Post-training dynamic INT8 quantization via ONNX Runtime, delivering a 75% storage reduction and sub-55 ms CPU inference.

---

## 2. High-Level System Flowchart

```mermaid
flowchart TD
    subgraph ClientLayer["Client & User Interface Layer"]
        UI["Streamlit Multi-Page Web App (Port 8501)"]
        CLI["Batch Verification CLI / Python SDK"]
    end

    subgraph APILayer["FastAPI Asynchronous Gateway (Port 8000)"]
        Router["FastAPI Application Router"]
        VHandler["Pydantic v2 Request Validation & Error Interceptor"]
        HealthRoute["/health & /model/info"]
        PredRoute["/predict & /predict/batch"]
        ExpRoute["/explain/{method}"]
    end

    subgraph ServiceLayer["Core Domain Services"]
        PredService["PredictionService (Singleton)"]
        ExpService["ExplanationService (Lazy Singleton)"]
        Registry["ModelRegistry (Auto-Fallback Engine)"]
        Cache["SHA-256 In-Memory LRU Explanation Cache"]
    end

    subgraph EngineLayer["Inference & Explainability Runtimes"]
        INT8["ONNX Runtime INT8 (Primary Production Engine)"]
        FP32["ONNX Runtime FP32 (Verified Fallback)"]
        PyTorch["PyTorch FP32 Reference & Captum/LIME Engine"]
    end

    subgraph StorageLayer["Serialized Artifacts"]
        ONNX_INT8_File["artifacts/onnx/.../model_int8.onnx (64.1 MB)"]
        ONNX_FP32_File["artifacts/onnx/.../model.onnx (255.4 MB)"]
        Torch_File["artifacts/models/.../model.safetensors (256.0 MB)"]
        Config_File["artifacts/config/inference_config.json"]
    end

    UI -->|HTTP POST JSON| Router
    CLI -->|HTTP POST JSON| Router
    Router --> VHandler
    VHandler --> HealthRoute
    VHandler --> PredRoute
    VHandler --> ExpRoute

    PredRoute --> PredService
    ExpRoute --> ExpService

    PredService --> Registry
    Registry -->|Priority 1| INT8
    Registry -->|Fallback| FP32
    Registry -->|Reference| PyTorch

    INT8 --> ONNX_INT8_File
    FP32 --> ONNX_FP32_File

    ExpService --> Cache
    ExpService --> PyTorch
    PyTorch --> Torch_File
```

---

## 3. Data Pipeline & Decision Architecture

```mermaid
flowchart LR
    A["Raw News Article (Title + Body)"] --> B["Text Preprocessing & Sanitization"]
    B --> C["WordPiece Tokenization (max_len=256)"]
    C --> D["ONNX INT8 Forward Pass (Logits)"]
    D --> E["Temperature Scaling (T=1.2715)"]
    E --> F["Calibrated Probabilities P(Fake)"]
    
    F --> G{"Decision Boundary"}
    G -->|P <= 0.45| H["LIKELY_REAL (Green)"]
    G -->|0.45 < P < 0.55| I["NEEDS_REVIEW (Amber)"]
    G -->|P >= 0.55| J["LIKELY_FAKE (Red)"]
```

---

## 4. Module Decomposition

### 4.1 Backend Service (`backend/app/`)
- `config.py`: Centralized environment configurations (`Pydantic Settings`), including CORS origins, model directory paths, thresholds, and sequence limits.
- `schemas/`: Strongly-typed Pydantic v2 schemas for all request payloads (`PredictionRequest`, `BatchPredictionRequest`, `ExplanationRequest`) and response models (`PredictionResponse`, `BatchPredictionResponse`, `ExplanationResponse`).
- `core/`: Logging standards and domain-specific exception hierarchies with custom FastAPI exception handlers.
- `services/`: Singleton implementations of `PredictionService` and `ExplanationService`, incorporating automatic runtime fallback and SHA-256 caching.
- `api/routes/`: Modular endpoints mounted under `/predict`, `/explain`, `/health`, and `/model`.

### 4.2 Frontend Web App (`frontend/`)
- Multi-page Streamlit application structure:
  - `app.py`: Central landing dashboard with system health monitors, metric widgets, and quick-access navigation.
  - `pages/1_Classifier.py`: Single-sample and CSV batch inference interfaces with preset article loaders.
  - `pages/2_Explainability.py`: Interactive token attribution studio powered by Captum and LIME.
  - `pages/3_Model_Insights.py`: Empirical calibration curves, INT8 parity audits, and hardware benchmark visualizers.
  - `pages/4_Experiments.py`: WELFake baselines, sequence length ablations, and shortcut-dependence audits.
  - `pages/5_About.py`: System architecture, research governance, and ethics statements.

### 4.3 Core ML Library (`src/fraudspotter/`)
- `data/`: Text cleaning, publisher artifact stripping, and parquet split loaders.
- `models/`: Classical ML pipeline definitions (MultinomialNB, LogisticRegression, LinearSVC).
- `evaluation/`: Bootstrap confidence intervals, McNemar pairwise statistical tests, and expected calibration error (ECE).
- `explainability/`: Integrated Gradients subword-to-word aligners, Paired LIME explainers, and explanation faithfulness evaluators.
- `inference/`: `ModelRegistry`, `ONNXPredictor`, and unified `FraudSpotterPredictor`.

---

## 5. Security, Reliability & Failure Modes

1. **Auto-Fallback Resilience**: If the INT8 ONNX runtime encounters an invalid instruction or failure, `ModelRegistry` falls back immediately to `onnx_fp32`, followed by `pytorch_fp32`.
2. **Denial-of-Service (DoS) Protection**:
   - Article body input capped at 20,000 characters.
   - Batch classification requests capped at 100 items per API call.
3. **Lazy Model Initialization**: PyTorch weights and Captum attribution modules are loaded into memory on-demand only when an explanation endpoint is invoked, keeping backend baseline memory under 200 MB.

