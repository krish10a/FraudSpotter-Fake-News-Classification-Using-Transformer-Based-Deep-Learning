"""
Health check endpoints for FraudSpotter API.
"""

from fastapi import APIRouter

from backend.app.config import settings
from backend.app.schemas.response import HealthResponse
from backend.app.services.prediction_service import prediction_service

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Check API operational health and model readiness status."""
    is_ready = prediction_service.is_ready()
    return HealthResponse(
        status="healthy" if is_ready else "degraded",
        model_loaded=is_ready,
        selected_runtime=prediction_service.active_runtime,
        model_name="distilbert_seq256",
        version=settings.API_VERSION,
        distilbert_checkpoint_status=prediction_service.distilbert_health.get("status", "unknown"),
        available_models=prediction_service.available_model_keys(),
    )
