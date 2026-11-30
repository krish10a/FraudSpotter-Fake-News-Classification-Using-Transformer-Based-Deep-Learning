"""
Consolidated Production Inference Interface for FraudSpotter.

Provides a unified facade across ONNX Runtime and PyTorch backends:
  - predict(title, body) -> Dict[str, Any]
  - predict_proba(title, body) -> np.ndarray
  - predict_batch(records) -> List[Dict[str, Any]]

Enforces standard label convention: REAL = 0, FAKE = 1.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from fraudspotter.inference.inference_config import InferenceConfig
from fraudspotter.inference.onnx_predictor import ONNXPredictor


class FraudSpotterPredictor:
    """Unified inference interface for news authenticity classification."""

    def __init__(
        self,
        config: Optional[InferenceConfig] = None,
        model_path: Optional[Path | str] = None,
        backend: Optional[str] = None,
        intra_op_threads: int = 4,
    ):
        self.config = config or InferenceConfig()
        if backend:
            self.config.backend = backend.lower()

        # Resolve model path
        resolved_path = model_path
        if resolved_path is None:
            if self.config.backend == "onnxruntime":
                resolved_path = self.config.onnx_int8_path or self.config.onnx_fp32_path
            else:
                resolved_path = self.config.model_path

        self.model_path = Path(resolved_path) if resolved_path else None
        self._engine = None
        self.intra_op_threads = intra_op_threads

        self._initialize_engine()

    def _initialize_engine(self) -> None:
        """Instantiate the configured inference engine."""
        if self.model_path is None or not self.model_path.exists():
            return

        if self.config.backend == "onnxruntime":
            self._engine = ONNXPredictor(
                onnx_model_path=self.model_path,
                config=self.config,
                intra_op_num_threads=self.intra_op_threads,
            )
        elif self.config.backend == "pytorch":
            from fraudspotter.inference.pytorch_predictor import PyTorchPredictor

            self._engine = PyTorchPredictor(
                model_path=self.model_path,
                config=self.config,
            )
        elif self.config.backend == "sklearn":
            from fraudspotter.inference.classical_predictor import ClassicalPredictor

            self._engine = ClassicalPredictor(
                model_path=self.model_path,
                model_key=self.config.model_name,
                config=self.config,
            )
        else:
            raise ValueError(f"Unsupported inference backend: {self.config.backend}")

    def predict_proba(self, title: str, body: str) -> np.ndarray:
        """Compute calibrated probabilities [P(REAL), P(FAKE)]."""
        if self._engine is None:
            raise RuntimeError(
                f"Predictor engine not initialized. Model path {self.model_path} not found."
            )
        return self._engine.predict_proba(title, body, apply_calibration=True)

    def predict(self, title: str, body: str) -> Dict[str, Any]:
        """Classify a single news article with title and body."""
        if self._engine is None:
            raise RuntimeError(
                f"Predictor engine not initialized. Model path {self.model_path} not found."
            )
        return self._engine.predict_one(title, body)

    def predict_batch(
        self, records: Union[List[Dict[str, str]], Tuple[List[str], List[str]]]
    ) -> List[Dict[str, Any]]:
        """Classify a batch of news articles."""
        if self._engine is None:
            raise RuntimeError(
                f"Predictor engine not initialized. Model path {self.model_path} not found."
            )

        if isinstance(records, tuple):
            titles, bodies = records
        else:
            titles = [r.get("title", "") for r in records]
            bodies = [r.get("body", "") for r in records]

        return self._engine.predict_batch(titles, bodies)


def create_predictor(
    config: Optional[Union[InferenceConfig, Path, str]] = None,
    backend: Optional[str] = None,
    precision: Optional[str] = None,
) -> FraudSpotterPredictor:
    """Factory function to build a production predictor instance."""
    if isinstance(config, InferenceConfig):
        cfg = config
    elif config and Path(config).exists():
        cfg = InferenceConfig.load_json(config)
    else:
        cfg = InferenceConfig()

    if backend:
        cfg.backend = backend
    if precision:
        cfg.precision = precision
    return FraudSpotterPredictor(config=cfg)
