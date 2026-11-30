"""
Pydantic Request Models for FraudSpotter API.
"""

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    """Payload for single news article prediction."""

    title: str = Field(default="", description="News article headline")
    body: str = Field(default="", description="News article main body text")
    model_id: str = Field(
        default="onnx_int8",
        description="Model key: onnx_int8, onnx_fp32, pytorch_fp32, linear_svm, logistic_word_char, naive_bayes",
    )

    @field_validator("title", "body")
    @classmethod
    def sanitize_strings(cls, v: Optional[str]) -> str:
        if v is None:
            return ""
        return str(v).strip()

    @field_validator("body")
    @classmethod
    def validate_inputs_not_both_empty(cls, v: str, info) -> str:
        title = info.data.get("title", "") if info.data else ""
        if not title and not v:
            raise ValueError("Both title and body cannot be empty. Please provide at least one.")
        if len(v) > 20000:
            raise ValueError(
                f"Body length exceeds maximum allowable character limit of 20,000 (received {len(v)})."
            )
        return v


class ArticleItem(BaseModel):
    """Individual article within a batch prediction request."""

    id: Optional[str] = Field(default=None, description="Optional client-provided tracking ID")
    title: str = Field(default="", description="News article headline")
    body: str = Field(default="", description="News article main body text")


class BatchPredictionRequest(BaseModel):
    """Payload for bounded batch news article prediction."""

    articles: List[ArticleItem] = Field(..., description="List of articles to classify")

    @field_validator("articles")
    @classmethod
    def validate_batch_size(cls, v: List[ArticleItem]) -> List[ArticleItem]:
        if not v:
            raise ValueError("Batch list cannot be empty.")
        if len(v) > 50:
            raise ValueError(f"Batch size exceeds maximum limit of 50 items (received {len(v)}).")
        return v


class ExplanationRequest(BaseModel):
    """Payload for requesting local token attributions."""

    title: str = Field(default="", description="News article headline")
    body: str = Field(default="", description="News article main body text")
    top_k: int = Field(
        default=10, ge=1, le=25, description="Number of top influential tokens to extract"
    )
    model_id: str = Field(
        default="onnx_int8",
        description="Model key: onnx_int8 (DistilBERT), linear_svm, logistic_word_char, naive_bayes",
    )
    n_steps: int = Field(
        default=24, ge=8, le=64, description="Riemann quadrature steps for Captum Integrated Gradients"
    )

    @field_validator("body")
    @classmethod
    def validate_inputs_not_both_empty(cls, v: str, info) -> str:
        title = info.data.get("title", "") if info.data else ""
        if not title and not v:
            raise ValueError("Both title and body cannot be empty for explanation generation.")
        return v
