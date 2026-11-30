"""Unit tests for ONNXPredictor."""

from pathlib import Path

import pytest

from fraudspotter.inference.inference_config import InferenceConfig
from fraudspotter.inference.onnx_predictor import ONNXPredictor


def test_onnx_predictor_initialization():
    model_path = Path("artifacts/onnx/distilbert_seq256_int8/model_int8.onnx")
    if not model_path.exists():
        pytest.skip("ONNX INT8 model not found")

    config = InferenceConfig(
        model_name="test_distilbert",
        temperature=1.2715,
        decision_threshold=0.50,
        review_margin=0.15,
        onnx_int8_path=str(model_path),
        tokenizer_name="artifacts/onnx/distilbert_seq256_int8",
    )

    predictor = ONNXPredictor(onnx_model_path=model_path, config=config)
    assert predictor.config.temperature == 1.2715
    assert predictor.config.decision_threshold == 0.50


def test_onnx_decision_category():
    model_path = Path("artifacts/onnx/distilbert_seq256_int8/model_int8.onnx")
    if not model_path.exists():
        pytest.skip("ONNX INT8 model not found")

    config = InferenceConfig(
        model_name="test_model",
        temperature=1.0,
        decision_threshold=0.50,
        review_margin=0.15,
        onnx_int8_path=str(model_path),
        tokenizer_name="artifacts/onnx/distilbert_seq256_int8",
    )
    predictor = ONNXPredictor(onnx_model_path=model_path, config=config)

    # Review zone: 0.50 +/- 0.15 -> [0.35, 0.65]
    assert predictor._determine_category(0.55) == "NEEDS_REVIEW"
    assert predictor._determine_category(0.45) == "NEEDS_REVIEW"
    assert predictor._determine_category(0.85) == "LIKELY_FAKE"
    assert predictor._determine_category(0.15) == "LIKELY_REAL"
