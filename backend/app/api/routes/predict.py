"""
Single-article classification endpoints.
"""

from fastapi import APIRouter

from backend.app.schemas.request import PredictionRequest
from backend.app.schemas.response import MultiModelComparisonResponse, PredictionResponse
from backend.app.services.prediction_service import prediction_service

router = APIRouter(tags=["Classification"])


@router.post("/predict", response_model=PredictionResponse)
def predict_news(request: PredictionRequest) -> PredictionResponse:
    """Classify a single news article with selected model and calibrated decision policies."""
    result = prediction_service.predict_single(
        title=request.title, body=request.body, model_id=request.model_id
    )
    return PredictionResponse(**result)


@router.post("/predict/compare", response_model=MultiModelComparisonResponse)
def predict_compare_models(request: PredictionRequest) -> MultiModelComparisonResponse:
    """Run all 4 FraudSpotter models on the same article for consensus comparison."""
    result = prediction_service.predict_compare_all(title=request.title, body=request.body)
    return MultiModelComparisonResponse(**result)
