"""
Pydantic Response Models for FraudSpotter API.
"""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """System health check payload."""

    status: str = Field(default="healthy", description="Application operational health")
    model_loaded: bool = Field(..., description="Whether predictor runtime is initialized")
    selected_runtime: str = Field(..., description="Active inference runtime")
    model_name: str = Field(..., description="Underlying model architecture")
    version: str = Field(default="1.0.0", description="API version")
    distilbert_checkpoint_status: str = Field(
        default="unknown", description="Whether local DistilBERT weights are fine-tuned or placeholder"
    )
    available_models: List[str] = Field(default_factory=list)


class ModelInfoResponse(BaseModel):
    """Model architecture and deployment metadata payload."""

    model_architecture: str
    sequence_length: int
    label_mapping: Dict[int, str]
    calibration_method: str
    temperature: float
    decision_threshold: float
    review_margin: float
    runtime_backend: str
    runtime_precision: str
    model_size_mb: float
    decision_policy_description: str


class PredictionResponse(BaseModel):
    """Structured response for single article prediction."""

    predicted_label: int = Field(..., description="0 for REAL, 1 for FAKE")
    predicted_class: str = Field(..., description="'REAL' or 'FAKE'")
    decision: str = Field(..., description="'LIKELY_REAL', 'LIKELY_FAKE', or 'NEEDS_REVIEW'")
    fake_probability: float = Field(..., description="Calibrated probability of Class 1 (FAKE)")
    real_probability: float = Field(..., description="Calibrated probability of Class 0 (REAL)")
    threshold: float = Field(..., description="Decision threshold applied")
    model_name: str = Field(..., description="Model identifier")
    runtime: str = Field(..., description="Active runtime backend")
    precision: str = Field(..., description="Model weight precision")
    sequence_length: int = Field(..., description="Max token sequence length")
    inference_latency_ms: float = Field(..., description="End-to-end inference latency in ms")
    model_key: Optional[str] = Field(default=None, description="Registry key used for prediction")
    checkpoint_warning: Optional[str] = Field(
        default=None, description="Optional diagnostic warning on local checkpoint state"
    )
    disclaimer: str = Field(
        default="Model estimates linguistic and stylistic patterns from training data. Does not verify factual ground truth.",
        description="Scientific and ethical disclaimer",
    )


class ModelCompareItem(BaseModel):
    """Single model outcome in 4-model consensus comparison."""

    model_key: str
    display_name: str
    family: str
    predicted_label: int
    predicted_class: str
    decision: str
    fake_probability: float
    real_probability: float
    inference_latency_ms: float
    checkpoint_status: str


class MultiModelComparisonResponse(BaseModel):
    """Consensus comparison across all 4 FraudSpotter models."""

    models: List[ModelCompareItem]
    consensus_class: str
    fake_votes: int
    real_votes: int
    total_models: int
    trained_consensus_class: str
    distilbert_checkpoint_warning: Optional[str] = None


class BatchItemResult(BaseModel):
    """Single prediction entry inside batch output."""

    id: Optional[str] = None
    predicted_label: int
    predicted_class: str
    decision: str
    fake_probability: float
    real_probability: float
    threshold: float
    inference_latency_ms: float


class BatchPredictionResponse(BaseModel):
    """Batch prediction results payload."""

    total_articles: int
    successful_predictions: int
    batch_latency_ms: float
    results: List[BatchItemResult]


class TokenAttribution(BaseModel):
    """Individual attributed token with directional weight."""

    token: str
    attribution: float
    influence_direction: str = Field(
        ..., description="'Pushes toward FAKE (+)' or 'Pushes toward REAL (-)'"
    )


class ExplanationResponse(BaseModel):
    """Detailed token-level explanation payload."""

    explanation_method: str
    model_key: str = "onnx_int8"
    predicted_class: str
    decision: str = "NEEDS_REVIEW"
    fake_probability: float
    real_probability: float = 0.5
    headline_attributions: List[TokenAttribution]
    body_attributions: List[TokenAttribution]
    top_fake_pushing_tokens: List[TokenAttribution]
    top_real_pushing_tokens: List[TokenAttribution]
    lime_headline_attributions: Optional[List[TokenAttribution]] = None
    lime_body_attributions: Optional[List[TokenAttribution]] = None
    n_steps: Optional[int] = None
    explanation_latency_ms: float
    checkpoint_warning: Optional[str] = None
    html_visualization: Optional[str] = None
