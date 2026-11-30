# 🛡️ FraudSpotter

> **An Explainable Transformer-Based Fake News Classification System Using DistilBERT, Classical Machine Learning and Model Compression**  
> *B.Tech Computer Science & Engineering Final Project*

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Production%20Ready-009688.svg)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React-19%20%2B%20Vite-61DAFB.svg)](https://react.dev/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-INT8%20Quantized-005CED.svg)](https://onnxruntime.ai/)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Tests: Pytest](https://img.shields.io/badge/Tests-50%2F50%20Passing-success.svg)](https://pytest.org/)

---

## 🚀 Key Highlights & Achievements

| Metric / Capability | Value / Result | Significance |
|---|---|---|
| **Validation Accuracy** | **99.25%** | Evaluated on WELFake frozen validation partition ($n=6,373$) |
| **Validation Macro-F1** | **0.9924** | DistilBERT Sequence Length 256 (Pareto Optimal) |
| **Model Size Reduction** | **64.27 MB** (-74.85%) | From 255.55 MB ONNX FP32 to ONNX INT8 Quantized (`99.7%` FP32/INT8 parity on n=1,000) |
| **CPU Inference Latency** | **52.57 ms / sample** | **2.24x faster** than baseline PyTorch FP32 on 4 threads |
| **Calibration Quality** | **ECE = 0.0048** | Reference PyTorch FP32 validation split ($T=1.2715$); INT8 audit achieves ECE = 0.0130 |
| **Axiomatic Explainability** | **Captum Integrated Gradients** | Gradient path integral over input embeddings (~4.6s) |
| **Local Surrogate XAI** | **Paired LIME** | 300–500 sample perturbation neighborhood (~44s) |
| **Statistical Verification** | **McNemar's $\chi^2 = 5.59$** | $p = 0.0181$ paired error reduction vs Linear SVM ($b=74, c=47$) on validation set |

---

## 🏛️ System Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                  REACT AFTER HOURS WEB WORKBENCH                       │
│  [Analyze & Batch]   [Explainability]   [Model Insights]   [Experiments]│
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ HTTP REST (JSON)
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                        FASTAPI BACKEND SERVICE                         │
│                                                                        │
│  ┌───────────────────────┐             ┌────────────────────────────┐  │
│  │ PredictionService     │             │ ExplanationService         │  │
│  │ (ONNX INT8 / FP32)    │             │ (PyTorch + Captum + LIME)  │  │
│  └───────────┬───────────┘             └─────────────┬──────────────┘  │
│              │                                       │                 │
│  ┌───────────▼───────────┐             ┌─────────────▼──────────────┐  │
│  │ ModelRegistry         │             │ SHA-256 Attribution Cache  │  │
│  │ Auto-fallback Engine  │             │ LRU Memory Store           │  │
│  └───────────────────────┘             └────────────────────────────┘  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Local Disk Checkpoints
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                        SERIALIZED ARTIFACTS                            │
│  • model_int8.onnx (64.1 MB)         • PyTorch best_model/ (256 MB)    │
│  • tokenizer/ vocabulary files       • inference_config.json           │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 💻 Quickstart: Running FraudSpotter

### 1. Environment & Model Artifact Setup
```bash
# Clone the repository
git clone https://github.com/krish10a/FraudSpotter-Fake-News-Classification-Using-Transformer-Based-Deep-Learning.git
cd FraudSpotter-Fake-News-Classification-Using-Transformer-Based-Deep-Learning

# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1  # Windows
# source .venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements-local.txt
```

- **Environment Variables**: Copy `.env.example` to `.env` and configure `VITE_API_BASE_URL` / `CORS_ORIGINS` as needed.
- **Model Artifacts**: Place the fine-tuned PyTorch checkpoint in `artifacts/models/distilbert/best_model/` (kept out of normal Git history via `.gitignore`) and run `python scripts/export_onnx.py` to generate `artifacts/onnx/distilbert_seq256_fp32/model.onnx` and `artifacts/onnx/distilbert_seq256_int8/model_int8.onnx`.

### 2. Deployment Targets
- **Capstone Presentation (GitHub Pages)**: Static 8-slide deck in `scrollcraft/builds/fraudspotter-presentation/` deployed to the `gh-pages` branch.
- **FraudSpotter Application**: React 19 + Vite frontend (`frontend/`, built with `npm run build` and `VITE_API_BASE_URL`) + FastAPI backend (`backend.app.main:app`).

### 2. Start the FastAPI REST Backend
```powershell
# Windows (explicitly uses .venv containing onnxruntime & PyTorch)
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
- **Interactive Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Health Check Endpoint**: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

### 3. Start the React After Hours Frontend
In a separate terminal:
```bash
cd frontend
npm install
npm run dev
```
- **Web Workbench**: [http://127.0.0.1:5173](http://127.0.0.1:5173)

---

## 🧪 Testing & Code Quality Gates

```bash
# Execute unit and integration test suite (50+ tests)
pytest -v

# Run Ruff linter
ruff check src backend frontend scripts tests

# Run Ruff formatter validation
ruff format --check src backend frontend scripts tests
```

---

## 📚 Complete Project Documentation

- **[Final Comprehensive Project Report](docs/FINAL_PROJECT_REPORT.md)**: Master 30-section capstone thesis.
- **[System Architecture](docs/SYSTEM_ARCHITECTURE.md)**: Architectural diagrams, microservice boundaries, data flow.
- **[REST API Documentation](docs/API_DOCUMENTATION.md)**: Detailed endpoint schemas, request/response payloads.
- **[Model Card](docs/MODEL_CARD.md)**: Intended uses, training parameters, compression benchmarks, ethical limits.
- **[Data Card](docs/DATA_CARD.md)**: WELFake composition, deduplication, MinHash LSH, stratification.
- **[Experiment Log](docs/EXPERIMENT_LOG.md)**: Chronological baseline evaluations and ablations.
- **[Deployment & Production Operations](docs/DEPLOYMENT_GUIDE.md)**: Docker containerization, configs, environment variables.
- **[Presentation Slide Deck Outline](docs/PRESENTATION_OUTLINE.md)**: 14-slide defense structure.
- **[Viva & Oral Defense Preparation Guide](docs/VIVA_PREPARATION.md)**: 32 deep technical questions & answers.

---

## ⚖️ Ethical Governance & Limitations

1. **Linguistic vs Factual Truth**: FraudSpotter classifies stylistic, rhetorical, and lexical markers in news articles. It does not connect to live news wires or knowledge graphs to independently verify factual claims.
2. **Mandatory Human-in-the-Loop**: Predictions falling within the uncertainty band ($[0.45, 0.55]$) are automatically assigned the `NEEDS_REVIEW` routing, requiring human editorial evaluation.
3. **No Autonomous Censorship**: Designed strictly as an editorial fact-checking assistant, not an automated deplatforming or censorship tool.

---

## 📜 License & Citation

Distributed under the Apache 2.0 License. See `LICENSE` for more information.

```bibtex
@misc{pandya2026fraudspotter,
  author = {Pandya, Krish},
  title = {FraudSpotter: An Explainable Transformer-Based Fake News Classification System Using DistilBERT, Classical Machine Learning and Model Compression},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/krish10a/FraudSpotter-Fake-News-Classification-Using-Transformer-Based-Deep-Learning}}
}
```
