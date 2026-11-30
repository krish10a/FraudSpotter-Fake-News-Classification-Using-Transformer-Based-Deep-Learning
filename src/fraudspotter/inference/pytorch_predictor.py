"""
PyTorch Inference Predictor for FraudSpotter.

Executes PyTorch CPU/GPU inference using fine-tuned DistilBERT models.
Maintains identical paired input contract, temperature scaling, and thresholding.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fraudspotter.inference.inference_config import InferenceConfig


class PyTorchPredictor:
    """PyTorch inference engine for DistilBERT news classification."""

    def __init__(
        self,
        model_path: Path | str,
        config: Optional[InferenceConfig] = None,
        device: Optional[str] = None,
    ):
        self.model_path = Path(model_path)
        self.config = config or InferenceConfig()

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_path),
            low_cpu_mem_usage=False,
        )
        self.model.to(self.device)
        self.model.eval()

    def _sanitize_input(self, text: Optional[str]) -> str:
        if text is None:
            return ""
        s = str(text).strip()
        return " ".join(s.split())

    def tokenize_paired(self, titles: List[str], bodies: List[str]) -> Dict[str, torch.Tensor]:
        clean_titles = [self._sanitize_input(t) for t in titles]
        clean_bodies = [self._sanitize_input(b) for b in bodies]
        clean_titles = [t if (t or b) else "[EMPTY]" for t, b in zip(clean_titles, clean_bodies)]

        encoded = self.tokenizer(
            clean_titles,
            clean_bodies,
            padding=True,
            truncation="longest_first",
            max_length=self.config.sequence_length,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        encoded.pop("token_type_ids", None)
        return {k: v.to(self.device) for k, v in encoded.items()}

    def predict_logits(self, titles: List[str], bodies: List[str]) -> np.ndarray:
        """Run PyTorch inference and return raw 2-class logits (N, 2)."""
        inputs = self.tokenize_paired(titles, bodies)
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits.detach().cpu().numpy()
        return np.asarray(logits, dtype=float)

    def predict_proba(self, title: str, body: str, apply_calibration: bool = True) -> np.ndarray:
        probs = self.predict_proba_batch([title], [body], apply_calibration=apply_calibration)
        return probs[0]

    def predict_proba_batch(
        self, titles: List[str], bodies: List[str], apply_calibration: bool = True
    ) -> np.ndarray:
        logits = self.predict_logits(titles, bodies)
        if apply_calibration and self.config.temperature > 0.0:
            logits = logits / self.config.temperature
        return softmax(logits, axis=1)

    def predict_one(self, title: str, body: str) -> Dict[str, Any]:
        return self.predict_batch([title], [body])[0]

    def predict_batch(self, titles: List[str], bodies: List[str]) -> List[Dict[str, Any]]:
        probs = self.predict_proba_batch(titles, bodies, apply_calibration=True)
        results = []

        thresh = self.config.decision_threshold
        margin = self.config.review_margin

        for p in probs:
            p_real = float(p[0])
            p_fake = float(p[1])

            pred_label = 1 if p_fake >= thresh else 0
            pred_class = self.config.id2label.get(pred_label, "FAKE" if pred_label == 1 else "REAL")

            if p_fake >= (thresh + margin):
                decision = "LIKELY_FAKE"
            elif p_fake <= (thresh - margin):
                decision = "LIKELY_REAL"
            else:
                decision = "NEEDS_REVIEW"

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
                    "inference_backend": "pytorch",
                    "precision": "fp32",
                }
            )

        return results
