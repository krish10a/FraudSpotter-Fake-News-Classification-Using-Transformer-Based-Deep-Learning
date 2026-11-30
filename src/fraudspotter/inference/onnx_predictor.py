"""
ONNX Runtime CPU Inference Predictor for FraudSpotter.

Executes low-latency CPU inference using optimized FP32 or quantized INT8 ONNX graphs.
Implements paired-input tokenization, temperature scaling, decision thresholding,
and structured prediction contracts.
"""

# ruff: noqa: I001
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch  # noqa: F401 - Initialize OpenMP on Windows
try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore[assignment]
from scipy.special import softmax
from transformers import AutoTokenizer

from fraudspotter.inference.inference_config import InferenceConfig


class ONNXPredictor:
    """Production CPU inference engine using ONNX Runtime."""

    def __init__(
        self,
        onnx_model_path: Path | str,
        config: Optional[InferenceConfig] = None,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
    ):
        if ort is None:
            raise RuntimeError(
                "onnxruntime is not installed in this Python environment. "
                "Run with .venv\\Scripts\\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"
            )
        self.model_path = Path(onnx_model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {self.model_path}")

        self.config = config or InferenceConfig()

        # Configure optimized ONNX Runtime CPU session
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options.intra_op_num_threads = intra_op_num_threads
        session_options.inter_op_num_threads = inter_op_num_threads

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.tokenizer_name)
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_name = self.session.get_outputs()[0].name

    def _sanitize_input(self, text: Optional[str]) -> str:
        """Sanitize raw text inputs handling None, non-string, unicode, and whitespace."""
        if text is None:
            return ""
        s = str(text).strip()
        # Collapse excessive whitespace
        s = " ".join(s.split())
        return s

    def tokenize_paired(self, titles: List[str], bodies: List[str]) -> Dict[str, np.ndarray]:
        """Tokenize paired (headline, body) inputs with longest_first truncation."""
        clean_titles = [self._sanitize_input(t) for t in titles]
        clean_bodies = [self._sanitize_input(b) for b in bodies]

        # Handle cases where both are completely empty
        clean_titles = [t if (t or b) else "[EMPTY]" for t, b in zip(clean_titles, clean_bodies)]

        encoded = self.tokenizer(
            clean_titles,
            clean_bodies,
            padding=True,
            truncation="longest_first",
            max_length=self.config.sequence_length,
            return_tensors="np",
        )

        ort_inputs = {}
        for name in self.input_names:
            if name in encoded:
                ort_inputs[name] = encoded[name].astype(np.int64)

        return ort_inputs

    def predict_logits(self, titles: List[str], bodies: List[str]) -> np.ndarray:
        """Run ONNX graph inference and return raw 2-class logits (N, 2)."""
        ort_inputs = self.tokenize_paired(titles, bodies)
        outputs = self.session.run([self.output_name], ort_inputs)
        return np.asarray(outputs[0], dtype=float)

    def predict_proba(self, title: str, body: str, apply_calibration: bool = True) -> np.ndarray:
        """Return calibrated 2-class probabilities [P(REAL), P(FAKE)] for a single sample."""
        probs = self.predict_proba_batch([title], [body], apply_calibration=apply_calibration)
        return probs[0]

    def predict_proba_batch(
        self, titles: List[str], bodies: List[str], apply_calibration: bool = True
    ) -> np.ndarray:
        """Return calibrated probabilities (N, 2) for batch inputs."""
        logits = self.predict_logits(titles, bodies)
        if apply_calibration and self.config.temperature > 0.0:
            logits = logits / self.config.temperature
        return softmax(logits, axis=1)

    def predict_one(self, title: str, body: str) -> Dict[str, Any]:
        """Predict structured result for a single news article."""
        return self.predict_batch([title], [body])[0]

    def _determine_category(self, p_fake: float) -> str:
        """Categorize prediction confidence with NEEDS_REVIEW margin."""
        thresh = self.config.decision_threshold
        margin = self.config.review_margin
        if p_fake >= (thresh + margin):
            return "LIKELY_FAKE"
        elif p_fake <= (thresh - margin):
            return "LIKELY_REAL"
        return "NEEDS_REVIEW"

    def predict_batch(self, titles: List[str], bodies: List[str]) -> List[Dict[str, Any]]:
        """Predict structured classification results for batch of news articles."""
        probs = self.predict_proba_batch(titles, bodies, apply_calibration=True)
        results = []

        thresh = self.config.decision_threshold

        for p in probs:
            p_real = float(p[0])
            p_fake = float(p[1])

            # Primary classification by decision threshold
            pred_label = 1 if p_fake >= thresh else 0
            pred_class = self.config.id2label.get(pred_label, "FAKE" if pred_label == 1 else "REAL")
            decision = self._determine_category(p_fake)

            results.append(
                {
                    "predicted_label": pred_label,
                    "predicted_class": pred_class,
                    "fake_probability": round(p_fake, 4),
                    "real_probability": round(p_real, 4),
                    "threshold": thresh,
                    "decision": decision,
                    "model_name": self.config.model_name,
                    "sequence_length": self.config.sequence_length,
                    "inference_backend": "onnxruntime",
                    "precision": self.config.precision,
                }
            )

        return results
