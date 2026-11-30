"""
Application configuration for the FraudSpotter FastAPI backend.
"""

import os
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """FraudSpotter API runtime and serving configuration."""

    API_TITLE: str = "FraudSpotter API"
    API_DESCRIPTION: str = (
        "Production API for Explainable Fake News Classification using DistilBERT and ONNX INT8"
    )
    API_VERSION: str = "1.0.0"

    HOST: str = os.getenv("FRAUDSPOTTER_HOST", "127.0.0.1")
    PORT: int = int(os.getenv("FRAUDSPOTTER_PORT", "8000"))

    # CORS configuration for React/Vite frontend and local API origins
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]

    # Model & Serving Decisions
    MODEL_RUNTIME: str = os.getenv("FRAUDSPOTTER_RUNTIME", "onnx_int8")
    FALLBACK_RUNTIME: str = "onnx_fp32"
    SEQUENCE_LENGTH: int = 256
    TEMPERATURE: float = 1.2715
    DECISION_THRESHOLD: float = 0.50
    REVIEW_MARGIN: float = 0.05

    # Operational Guards
    MAX_BATCH_SIZE: int = 50
    MAX_BODY_CHARS: int = 20000
    MAX_HEADLINE_CHARS: int = 500
    MAX_EXPLANATION_TOP_K: int = 20
    INTRA_OP_THREADS: int = 4

    # Artifact Directories
    REPO_ROOT_DIR: Path = REPO_ROOT
    MODELS_DIR: Path = REPO_ROOT / "models"
    ARTIFACTS_DIR: Path = REPO_ROOT / "artifacts"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
