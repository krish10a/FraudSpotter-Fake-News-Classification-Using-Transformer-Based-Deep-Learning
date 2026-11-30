"""
Paired-Input LIME Explainer for FraudSpotter.

Maintains paired (headline, body) input integrity by explaining headline and body separately:
  1. Headline explanation: perturbs headline words while holding body text constant.
  2. Body explanation: perturbs body words while holding headline text constant.

Adheres strictly to canonical label convention: Class 0 = REAL, Class 1 = FAKE.
"""

import re
import time
from typing import Any, Callable, Dict, List

import numpy as np
from sklearn.linear_model import Ridge

try:
    from lime.lime_text import LimeTextExplainer
except ImportError:
    LimeTextExplainer = None  # type: ignore[assignment]


class PairedLIMEExplainer:
    """LIME explainer that respects paired headline/body input boundaries."""

    def __init__(
        self,
        predict_proba_fn: Callable[[List[str], List[str]], np.ndarray],
        num_samples: int = 1000,
        random_state: int = 42,
    ):
        self.predict_proba_fn = predict_proba_fn
        self.num_samples = num_samples
        self.random_state = random_state
        # Index 0 = REAL, Index 1 = FAKE
        self.class_names = ["REAL", "FAKE"]
        self.explainer = (
            LimeTextExplainer(
                class_names=self.class_names,
                random_state=self.random_state,
            )
            if LimeTextExplainer is not None
            else None
        )

    def _surrogate_explain(
        self,
        text_instance: str,
        classifier_fn: Callable[[List[str]], np.ndarray],
        num_features: int,
    ) -> tuple[List[Dict[str, Any]], float, float]:
        """Pure scikit-learn local sparse linear perturbation fallback when lime is unavailable."""
        words = re.findall(r"\S+", text_instance)
        unique_words = list(dict.fromkeys(words))
        if not unique_words:
            return [], 0.0, 0.5

        rng = np.random.default_rng(self.random_state)
        n_samples = min(max(32, self.num_samples), 160)
        n_vocab = len(unique_words)
        masks = np.ones((n_samples, n_vocab), dtype=float)
        perturbed_texts: List[str] = [text_instance]
        for i in range(1, n_samples):
            keep = rng.random(n_vocab) > 0.35
            if not keep.any():
                keep[rng.integers(0, n_vocab)] = True
            masks[i] = keep.astype(float)
            kept_set = {unique_words[idx] for idx, k in enumerate(keep) if k}
            perturbed_texts.append(" ".join(w for w in words if w in kept_set) or " ")

        probs = classifier_fn(perturbed_texts)[:, 1]
        dists = np.linalg.norm(1.0 - masks, axis=1)
        weights = np.exp(-(dists ** 2) / max(1.0, n_vocab * 0.25))
        reg = Ridge(alpha=1.0, random_state=self.random_state)
        reg.fit(masks, probs, sample_weight=weights)

        coefs = reg.coef_
        top_idx = np.argsort(np.abs(coefs))[::-1][: max(1, num_features)]
        attributions = [
            {"token": str(unique_words[idx]), "weight": round(float(coefs[idx]), 4)}
            for idx in top_idx
        ]
        return attributions, float(reg.intercept_), float(probs[0])

    def explain_headline(
        self, headline: str, fixed_body: str, num_features: int = 10
    ) -> Dict[str, Any]:
        """Explain headline influence by perturbing headline and keeping body fixed."""
        start_time = time.perf_counter()
        if not str(headline or "").strip():
            return {
                "component": "headline",
                "runtime_ms": 0.0,
                "attributions": [],
                "intercept": 0.0,
                "local_pred": None,
            }

        def headline_predict_wrapper(perturbed_headlines: List[str]) -> np.ndarray:
            # Replicate fixed body for every perturbed headline
            bodies = [fixed_body] * len(perturbed_headlines)
            return self.predict_proba_fn(perturbed_headlines, bodies)

        if self.explainer is not None:
            exp = self.explainer.explain_instance(
                text_instance=headline,
                classifier_fn=headline_predict_wrapper,
                num_features=max(1, num_features),
                num_samples=self.num_samples,
                labels=(1,),  # Target Class 1 = FAKE
            )
            attributions = [
                {"token": str(token), "weight": round(float(weight), 4)}
                for token, weight in exp.as_list(label=1)
            ]
            intercept = float(exp.intercept.get(1, 0.0))
            local_pred = float(exp.local_pred[0]) if hasattr(exp, "local_pred") else None
        else:
            attributions, intercept, local_pred = self._surrogate_explain(
                headline, headline_predict_wrapper, num_features
            )
        runtime_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "component": "headline",
            "runtime_ms": round(runtime_ms, 2),
            "attributions": attributions,
            "intercept": intercept,
            "local_pred": local_pred,
        }

    def explain_body(
        self, fixed_headline: str, body: str, num_features: int = 10
    ) -> Dict[str, Any]:
        """Explain body influence by perturbing body and keeping headline fixed."""
        start_time = time.perf_counter()
        if not str(body or "").strip():
            return {
                "component": "body",
                "runtime_ms": 0.0,
                "attributions": [],
                "intercept": 0.0,
                "local_pred": None,
            }

        def body_predict_wrapper(perturbed_bodies: List[str]) -> np.ndarray:
            headlines = [fixed_headline] * len(perturbed_bodies)
            return self.predict_proba_fn(headlines, perturbed_bodies)

        if self.explainer is not None:
            exp = self.explainer.explain_instance(
                text_instance=body,
                classifier_fn=body_predict_wrapper,
                num_features=max(1, num_features),
                num_samples=self.num_samples,
                labels=(1,),  # Target Class 1 = FAKE
            )
            attributions = [
                {"token": str(token), "weight": round(float(weight), 4)}
                for token, weight in exp.as_list(label=1)
            ]
            intercept = float(exp.intercept.get(1, 0.0))
            local_pred = float(exp.local_pred[0]) if hasattr(exp, "local_pred") else None
        else:
            attributions, intercept, local_pred = self._surrogate_explain(
                body, body_predict_wrapper, num_features
            )
        runtime_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "component": "body",
            "runtime_ms": round(runtime_ms, 2),
            "attributions": attributions,
            "intercept": intercept,
            "local_pred": local_pred,
        }

    def explain_article(self, title: str, body: str, num_features: int = 10) -> Dict[str, Any]:
        """Generate comprehensive paired LIME explanations for both headline and body."""
        headline_res = self.explain_headline(title, body, num_features=num_features)
        body_res = self.explain_body(title, body, num_features=num_features)

        # Baseline prediction
        base_prob = self.predict_proba_fn([title], [body])[0]
        fake_prob = float(base_prob[1])

        return {
            "method": "LIME_Paired",
            "fake_probability": round(fake_prob, 4),
            "real_probability": round(float(base_prob[0]), 4),
            "predicted_class": "FAKE" if fake_prob >= 0.50 else "REAL",
            "headline_explanation": headline_res,
            "body_explanation": body_res,
            "total_runtime_ms": round(headline_res["runtime_ms"] + body_res["runtime_ms"], 2),
        }
