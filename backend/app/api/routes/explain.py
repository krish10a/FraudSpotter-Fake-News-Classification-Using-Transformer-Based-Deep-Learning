"""
Explainability endpoints for local token-level attribution.
"""

from fastapi import APIRouter, Path, Query

from backend.app.schemas.request import ExplanationRequest
from backend.app.schemas.response import ExplanationResponse
from backend.app.services.explanation_service import explanation_service

router = APIRouter(prefix="/explain", tags=["Explainability"])


@router.get("/global/{model_key}")
def explain_global_features(
    model_key: str = Path(..., description="Classical model key: logistic_word_char, linear_svm, naive_bayes"),
    top_k: int = Query(default=20, ge=5, le=50),
):
    """Retrieve global top n-gram weights pushing predictions toward FAKE (+) or REAL (-)."""
    return explanation_service.get_global_feature_importance(model_key=model_key, top_k=top_k)


@router.post("/{method}", response_model=ExplanationResponse)
def explain_prediction(
    request: ExplanationRequest,
    method: str = Path(
        ..., description="Explanation engine: 'integrated_gradients', 'lime', 'both', or 'classical_weights'"
    ),
) -> ExplanationResponse:
    """Generate local token attributions pushing toward FAKE (+) or REAL (-)."""
    result = explanation_service.explain(
        title=request.title,
        body=request.body,
        method=method,
        top_k=request.top_k,
        model_id=request.model_id,
        n_steps=request.n_steps,
    )
    return ExplanationResponse(**result)
