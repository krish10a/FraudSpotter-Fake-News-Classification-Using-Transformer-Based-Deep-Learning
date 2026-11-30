"""
Classical Scikit-Learn Inference Predictor for FraudSpotter.

Supports trained TF-IDF classical baselines saved under artifacts/models/classical/:
  - linear_svm: LinearSVC (Word + Char TF-IDF)
  - logistic_word_char: Logistic Regression (Word + Char TF-IDF)
  - naive_bayes: Multinomial Naive Bayes (Word TF-IDF)

Matches the exact training concatenation format ("TITLE: {title} BODY: {body}")
and conforms to the unified FraudSpotter prediction contract (0=REAL, 1=FAKE).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from scipy.special import expit

from fraudspotter.inference.inference_config import InferenceConfig


class ClassicalPredictor:
    """Unified inference wrapper for classical joblib sklearn pipelines."""

    def __init__(
        self,
        model_path: Path | str,
        model_key: str,
        config: Optional[InferenceConfig] = None,
        invert_polarity: bool = True,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Classical pipeline file not found: {self.model_path}")

        self.model_key = model_key
        self.config = config or InferenceConfig(model_name=model_key, backend="sklearn", precision="fp32")
        self.pipeline = joblib.load(self.model_path)
        # Saved classical checkpoints in welfake_v1 had raw_0=FAKE, raw_1=REAL due to 1 - original_label
        self.invert_polarity = invert_polarity

    @staticmethod
    def _format_paired_input(title: Optional[str], body: Optional[str]) -> str:
        """Format title and body identically to WELFake processed combined_text."""
        t = " ".join(str(title or "").strip().split())
        b = " ".join(str(body or "").strip().split())
        if t and b:
            return f"TITLE: {t} BODY: {b}"
        if t:
            return f"TITLE: {t}"
        if b:
            return f"BODY: {b}"
        return "[EMPTY]"

    def predict_proba_batch(
        self, titles: List[str], bodies: List[str], apply_calibration: bool = True
    ) -> np.ndarray:
        """Return 2-class probabilities [P(REAL), P(FAKE)] for batch inputs."""
        texts = [self._format_paired_input(t, b) for t, b in zip(titles, bodies)]
        if hasattr(self.pipeline, "predict_proba"):
            probs = np.asarray(self.pipeline.predict_proba(texts), dtype=float)
            if self.invert_polarity:
                return probs[:, [1, 0]]
            return probs

        # Fallback for margin-based LinearSVC: sigmoid conversion from decision margin
        margins = np.asarray(self.pipeline.decision_function(texts), dtype=float).ravel()
        p_pos = expit(margins)
        if self.invert_polarity:
            p_real = p_pos
            p_fake = 1.0 - p_real
        else:
            p_fake = p_pos
            p_real = 1.0 - p_fake
        return np.column_stack([p_real, p_fake])

    def predict_proba(self, title: str, body: str, apply_calibration: bool = True) -> np.ndarray:
        """Return 2-class probability array [P(REAL), P(FAKE)] for a single article."""
        return self.predict_proba_batch([title], [body], apply_calibration=apply_calibration)[0]

    def _determine_category(self, p_fake: float) -> str:
        thresh = self.config.decision_threshold
        margin = self.config.review_margin
        if p_fake >= (thresh + margin):
            return "LIKELY_FAKE"
        if p_fake <= (thresh - margin):
            return "LIKELY_REAL"
        return "NEEDS_REVIEW"

    def predict_one(self, title: str, body: str) -> Dict[str, Any]:
        """Predict structured result for a single article."""
        return self.predict_batch([title], [body])[0]

    def predict_batch(self, titles: List[str], bodies: List[str]) -> List[Dict[str, Any]]:
        """Predict structured results for a batch of articles."""
        probs = self.predict_proba_batch(titles, bodies, apply_calibration=True)
        thresh = self.config.decision_threshold
        results: List[Dict[str, Any]] = []

        for p in probs:
            p_real = float(p[0])
            p_fake = float(p[1])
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
                    "model_name": self.model_key,
                    "sequence_length": 0,
                    "inference_backend": "sklearn",
                    "precision": "tfidf_fp32",
                }
            )
        return results
