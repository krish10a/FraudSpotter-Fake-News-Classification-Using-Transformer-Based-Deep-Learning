# Deployment & Production Operations Guide — FraudSpotter

## 1. System Requirements & Prerequisites

### Minimum Hardware Requirements
- **CPU**: Dual-Core x86_64 CPU (Intel Core i3 / AMD Ryzen 3 or higher).
- **RAM**: 4 GB minimum (8 GB recommended for full batch operations).
- **Disk Storage**: 500 MB free space (INT8 ONNX model is 64.1 MB).
- **OS**: Windows 10/11, Ubuntu 20.04+, or macOS (x86_64 or Apple Silicon).

### Software Environment
- Python 3.11 or 3.12.
- Virtual environment package manager (`uv` recommended for 10x faster dependency resolution, or standard `venv`).

---

## 2. Installation & Quickstart

### 2.1 Clone Repository & Setup Environment
```bash
git clone https://github.com/krish10a/FraudSpotter-Fake-News-Classification-Using-Transformer-Based-Deep-Learning.git
cd FraudSpotter-Fake-News-Classification-Using-Transformer-Based-Deep-Learning

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Install dependencies via uv (or pip)
pip install -r requirements.txt
```

---

## 3. Running Services Locally

FraudSpotter operates as a decoupled microservices architecture with a FastAPI REST backend and a Streamlit dashboard.

### 3.1 Start the FastAPI Backend
```bash
# Start backend on 127.0.0.1:8000
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
- Verify API health: `curl http://127.0.0.1:8000/health`
- Explore interactive API documentation: `http://127.0.0.1:8000/docs`

### 3.2 Start the Streamlit Frontend Dashboard
In a separate terminal (with virtual environment activated):
```bash
streamlit run frontend/app.py --server.port 8501
```
- Access web application: `http://localhost:8501`

---

## 4. Configuration & Environment Variables

Create a local `.env` file in the project root (reference `.env.example`):

```bash
# Server Configuration
FRAUDSPOTTER_API_HOST=127.0.0.1
FRAUDSPOTTER_API_PORT=8000
FRAUDSPOTTER_API_URL=http://127.0.0.1:8000

# Runtime Engine Settings
FRAUDSPOTTER_RUNTIME=onnx_int8
FRAUDSPOTTER_FALLBACK_RUNTIME=onnx_fp32
FRAUDSPOTTER_INTRA_OP_THREADS=4

# Decision Boundaries & Calibration
FRAUDSPOTTER_DECISION_THRESHOLD=0.50
FRAUDSPOTTER_REVIEW_MARGIN=0.05
FRAUDSPOTTER_TEMPERATURE=1.2715
```

---

## 5. Docker Deployment

### 5.1 Dockerfile Structure
```dockerfile
FROM python:3.12-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

# Copy dependencies and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source and model artifacts
COPY src/ src/
COPY backend/ backend/
COPY artifacts/ artifacts/
COPY configs/ configs/

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 5.2 Build & Run Docker Container
```bash
# Build Docker image
docker build -t fraudspotter-api:latest .

# Run container with 4 CPU threads and 2 GB memory ceiling
docker run -d -p 8000:8000 --cpus=4 --memory=2g --name fraudspotter fraudspotter-api:latest

# Check container logs
docker logs -f fraudspotter
```

---

## 6. Verification & Automated Health Testing

Verify all components pass automated test suites:
```bash
# Run complete test suite (unit, integration, API tests)
pytest -v

# Run linting check
ruff check src backend frontend scripts tests

# Run formatting validation
ruff format --check src backend frontend scripts tests
```

