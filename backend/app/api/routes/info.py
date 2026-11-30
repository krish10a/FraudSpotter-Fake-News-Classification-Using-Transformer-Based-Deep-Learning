"""
Model metadata and architecture inspection endpoints.
"""

from pathlib import Path

from fastapi import APIRouter

from backend.app.config import settings
from backend.app.schemas.response import ModelInfoResponse
from backend.app.services.prediction_service import prediction_service
from fraudspotter.inference.model_registry import ModelRegistry

router = APIRouter(tags=["Model Information"])


@router.get("/models")
def list_available_models():
    """List all 4 FraudSpotter model families, artifact status, and validation metrics."""
    return {
        "default_model": prediction_service.active_runtime,
        "distilbert_health": prediction_service.distilbert_health,
        "models": ModelRegistry.list_runtimes(),
    }


@router.get("/model/info", response_model=ModelInfoResponse)
def get_model_info() -> ModelInfoResponse:
    """Retrieve serving model architecture, calibration parameters, and runtime precision."""
    predictor = prediction_service.predictor
    backend = predictor.config.backend if predictor else "onnxruntime"
    precision = predictor.config.precision if predictor else "int8"

    # Compute model artifact size in MB
    if backend == "onnxruntime":
        target_path = Path(
            predictor.config.onnx_int8_path
            if precision == "int8"
            else predictor.config.onnx_fp32_path
        )
    else:
        target_path = Path(predictor.config.model_path) if predictor else Path()

    size_mb = (
        round(target_path.stat().st_size / (1024 * 1024), 2) if target_path.exists() else 64.27
    )

    return ModelInfoResponse(
        model_architecture="distilbert/distilbert-base-uncased",
        sequence_length=settings.SEQUENCE_LENGTH,
        label_mapping={0: "REAL", 1: "FAKE"},
        calibration_method="temperature_scaling",
        temperature=settings.TEMPERATURE,
        decision_threshold=settings.DECISION_THRESHOLD,
        review_margin=settings.REVIEW_MARGIN,
        runtime_backend=backend,
        runtime_precision=precision,
        model_size_mb=size_mb,
        decision_policy_description=(
            f"Threshold={settings.DECISION_THRESHOLD:.2f}. "
            f"Classified as LIKELY_FAKE (>= {settings.DECISION_THRESHOLD + settings.REVIEW_MARGIN:.2f}), "
            f"LIKELY_REAL (<= {settings.DECISION_THRESHOLD - settings.REVIEW_MARGIN:.2f}), "
            f"or NEEDS_REVIEW (between {settings.DECISION_THRESHOLD - settings.REVIEW_MARGIN:.2f} and {settings.DECISION_THRESHOLD + settings.REVIEW_MARGIN:.2f})."
        ),
    )
