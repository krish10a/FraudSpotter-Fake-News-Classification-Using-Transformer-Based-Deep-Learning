"""Unit tests for the unified FraudSpotterPredictor pipeline."""

from pathlib import Path

import pytest

from fraudspotter.inference.inference_config import InferenceConfig
from fraudspotter.inference.predictor import FraudSpotterPredictor, create_predictor


def test_create_predictor_factory():
    model_path = Path("artifacts/onnx/distilbert_seq256_int8/model_int8.onnx")
    if not model_path.exists():
        pytest.skip("ONNX INT8 model not found")

    config = InferenceConfig(
        model_name="distilbert_seq256",
        backend="onnxruntime",
        precision="int8",
        temperature=1.2715,
        decision_threshold=0.50,
        review_margin=0.15,
        onnx_int8_path=str(model_path),
        tokenizer_name="artifacts/onnx/distilbert_seq256_int8",
    )
    predictor = create_predictor(config)
    assert isinstance(predictor, FraudSpotterPredictor)
    assert predictor.config.backend == "onnxruntime"


def test_inference_config_serialization(tmp_path):
    config = InferenceConfig(
        model_name="distilbert_seq256",
        backend="onnxruntime",
        temperature=1.2715,
        decision_threshold=0.50,
        review_margin=0.15,
    )
    save_file = tmp_path / "inference_config.json"
    config.to_json(save_file)

    loaded = InferenceConfig.from_json(save_file)
    assert loaded.model_name == config.model_name
    assert loaded.backend == config.backend
    assert loaded.temperature == config.temperature
    assert loaded.decision_threshold == config.decision_threshold
    assert loaded.review_margin == config.review_margin
