"""
Batch classification endpoints.
"""

from fastapi import APIRouter

from backend.app.schemas.request import BatchPredictionRequest
from backend.app.schemas.response import BatchPredictionResponse
from backend.app.services.prediction_service import prediction_service

router = APIRouter(tags=["Classification"])


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch_news(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Classify a bounded batch of news articles (max 50 records)."""
    articles_data = [item.model_dump() for item in request.articles]
    batch_res = prediction_service.predict_batch(articles_data)
    return BatchPredictionResponse(**batch_res)
