"""
Explanation Service for FraudSpotter FastAPI Backend.

Executes on-demand local & global explainability across all 4 models:
  1. Captum Layer Integrated Gradients (DistilBERT, Platt temperature scaled)
  2. Paired LIME (independent headline & body perturbations)
  3. Combined IG + LIME (preserves BOTH attribution tracks cleanly)
  4. Classical Exact Linear/NB Attributions & Global N-Gram Weights
     (Linear SVM, Logistic Regression Word+Char, Multinomial Naive Bayes)
"""

import hashlib
import threading
import time
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from backend.app.config import settings
from backend.app.core.exceptions import ExplanationFailedException
from backend.app.core.logging import get_logger
from backend.app.services.prediction_service import prediction_service
from fraudspotter.explainability.integrated_gradients import (
    compute_integrated_gradients_explanation,
)
from fraudspotter.explainability.lime_explainer import PairedLIMEExplainer
from fraudspotter.explainability.lr_coefficients import (
    compute_classical_token_attributions,
    extract_top_lr_coefficients,
)
from fraudspotter.inference.model_registry import ModelRegistry

logger = get_logger("fraudspotter.explanation_service")

CLASSICAL_MODEL_KEYS = {"linear_svm", "logistic_word_char", "naive_bayes"}


def _decision_category(p_fake: float) -> str:
    thresh = settings.DECISION_THRESHOLD
    margin = settings.REVIEW_MARGIN
    if p_fake >= (thresh + margin):
        return "LIKELY_FAKE"
    if p_fake <= (thresh - margin):
        return "LIKELY_REAL"
    return "NEEDS_REVIEW"


class ExplanationService:
    """Provides local token attributions & global feature importances across all 4 models."""

    def __init__(self):
        self._model: Optional[AutoModelForSequenceClassification] = None
        self._tokenizer: Optional[AutoTokenizer] = None
        self._lime_explainer: Optional[PairedLIMEExplainer] = None
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._load_lock = threading.Lock()
        self.device = torch.device("cpu")
        self.model_path = settings.ARTIFACTS_DIR / "models/distilbert/best_model"
        self.distilbert_health = ModelRegistry.check_distilbert_checkpoint_health()

    def _ensure_models_loaded(self) -> None:
        """Lazy-load the PyTorch model and tokenizer for gradient-based explanations."""
        if self._model is not None and self._tokenizer is not None and self._lime_explainer is not None:
            return

        with self._load_lock:
            if self._model is not None and self._tokenizer is not None and self._lime_explainer is not None:
                return

            logger.info(f"Loading PyTorch explanation model from: {self.model_path}...")
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    str(self.model_path),
                    low_cpu_mem_usage=False,
                )
                self._model.to(self.device)
                self._model.eval()

            # Predict function for LIME with Platt scaling parity
                def predict_proba_lime(headlines: List[str], bodies: List[str]):
                    enc = self._tokenizer(
                        headlines,
                        bodies,
                        padding=True,
                        truncation="longest_first",
                        max_length=settings.SEQUENCE_LENGTH,
                        return_token_type_ids=False,
                        return_tensors="pt",
                    )
                    with torch.no_grad():
                        logits = self._model(
                            input_ids=enc["input_ids"].to(self.device),
                            attention_mask=enc["attention_mask"].to(self.device),
                        ).logits
                        if settings.TEMPERATURE > 0:
                            logits = logits / settings.TEMPERATURE
                        probs = torch.softmax(logits, dim=1).cpu().numpy()
                    return probs

                self._lime_explainer = PairedLIMEExplainer(
                    predict_proba_fn=predict_proba_lime,
                    num_samples=250,
                    random_state=42,
                )
                logger.info("[PASS] Explanation models initialized successfully.")
            except Exception as e:
                logger.error(f"Failed to load PyTorch explanation models: {e}", exc_info=True)
                raise ExplanationFailedException(f"Failed to load explanation models: {str(e)}")

    def _make_cache_key(
        self, title: str, body: str, method: str, top_k: int, model_id: str, n_steps: int
    ) -> str:
        content = f"{title.strip()}|||{body.strip()}|||{method}|||{top_k}|||{model_id}|||{n_steps}"
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @staticmethod
    def _format_token_list(items: List[Dict[str, Any]], score_key: str = "attribution") -> List[Dict[str, Any]]:
        return [
            {
                "token": str(x["token"]),
                "attribution": round(float(x[score_key]), 4),
                "influence_direction": (
                    "Pushes toward FAKE (+)"
                    if float(x[score_key]) > 0
                    else "Pushes toward REAL (-)"
                ),
            }
            for x in items
        ]

    def get_global_feature_importance(
        self, model_key: str = "logistic_word_char", top_k: int = 25
    ) -> Dict[str, Any]:
        """Return top global FAKE/REAL n-gram coefficients for a fitted classical model."""
        key = model_key.lower().strip()
        if key not in CLASSICAL_MODEL_KEYS:
            raise ValueError(
                f"Global coefficients are supported for {sorted(CLASSICAL_MODEL_KEYS)}, got '{key}'."
            )
        predictor = prediction_service.get_predictor_for(key)
        pipeline = predictor._engine.pipeline
        invert = bool(getattr(predictor._engine, "invert_polarity", True))
        coeffs = extract_top_lr_coefficients(pipeline=pipeline, top_k=top_k, invert_polarity=invert)
        return {
            "model_key": key,
            "model_name": ModelRegistry.RUNTIMES[key]["name"],
            "top_k": top_k,
            **coeffs,
        }

    def explain(
        self,
        title: str,
        body: str,
        method: str = "integrated_gradients",
        top_k: int = 10,
        model_id: str = "onnx_int8",
        n_steps: int = 24,
    ) -> Dict[str, Any]:
        """Generate structured explanation with full sequence attributions and top-k summary."""
        model_key = (model_id or "onnx_int8").lower().strip()
        method_clean = method.lower().strip()

        valid_methods = {"integrated_gradients", "lime", "both", "classical_weights"}
        if method_clean not in valid_methods:
            raise ValueError(
                f"Unsupported explanation method '{method}'. Must be one of {sorted(valid_methods)}."
            )

        # If a classical model is selected, compute exact linear/NB token weights in <5 ms
        if model_key in CLASSICAL_MODEL_KEYS or method_clean == "classical_weights":
            target_classical = model_key if model_key in CLASSICAL_MODEL_KEYS else "logistic_word_char"
            cache_key = self._make_cache_key(title, body, "classical_weights", top_k, target_classical, 0)
            if cache_key in self._cache:
                return self._cache[cache_key]

            t0 = time.perf_counter()
            pred_res = prediction_service.predict_single(title=title, body=body, model_id=target_classical)
            predictor = prediction_service.get_predictor_for(target_classical)
            invert = bool(getattr(predictor._engine, "invert_polarity", True))
            raw_cls = compute_classical_token_attributions(
                pipeline=predictor._engine.pipeline,
                title=title,
                body=body,
                invert_polarity=invert,
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0

            response = {
                "explanation_method": "classical_weights",
                "model_key": target_classical,
                "predicted_class": pred_res["predicted_class"],
                "decision": pred_res["decision"],
                "fake_probability": pred_res["fake_probability"],
                "real_probability": pred_res["real_probability"],
                "headline_attributions": self._format_token_list(raw_cls["headline_explanations"]),
                "body_attributions": self._format_token_list(raw_cls["body_explanations"]),
                "top_fake_pushing_tokens": self._format_token_list(raw_cls["top_fake_tokens"][:top_k]),
                "top_real_pushing_tokens": self._format_token_list(raw_cls["top_real_tokens"][:top_k]),
                "lime_headline_attributions": None,
                "lime_body_attributions": None,
                "n_steps": None,
                "explanation_latency_ms": round(lat_ms, 2),
                "checkpoint_warning": None,
                "html_visualization": None,
            }
            self._store_cache(cache_key, response)
            return response

        # Transformer explainability (Captum IG / Paired LIME / Both)
        cache_key = self._make_cache_key(title, body, method_clean, top_k, model_key, n_steps)
        if cache_key in self._cache:
            logger.info("Serving explanation from cache.")
            return self._cache[cache_key]

        self._ensure_models_loaded()
        start_time = time.perf_counter()

        try:
            ig_result = None
            if method_clean in ["integrated_gradients", "both"]:
                ig_result = compute_integrated_gradients_explanation(
                    title=title,
                    body=body,
                    model=self._model,
                    tokenizer=self._tokenizer,
                    n_steps=n_steps,
                    max_length=settings.SEQUENCE_LENGTH,
                    temperature=settings.TEMPERATURE,
                    decision_threshold=settings.DECISION_THRESHOLD,
                    review_margin=settings.REVIEW_MARGIN,
                )

            lime_head, lime_body = None, None
            if method_clean in ["lime", "both"]:
                lime_head = self._lime_explainer.explain_headline(
                    headline=title, fixed_body=body, num_features=top_k
                )
                lime_body = self._lime_explainer.explain_body(
                    body=body, fixed_headline=title, num_features=top_k
                )

            latency_ms = (time.perf_counter() - start_time) * 1000.0
            ckpt_warn = (
                None
                if self.distilbert_health.get("is_fine_tuned", False)
                else self.distilbert_health.get("detail")
            )

            if ig_result is not None:
                # Preserve FULL headline and body token window (never slice [:top_k]!)
                headline_attrs = self._format_token_list(ig_result["headline_explanations"])
                body_attrs = self._format_token_list(ig_result["body_explanations"])
                # Re-rank top_k from FULL word attributions
                all_ig = headline_attrs + body_attrs
                top_fake = sorted(
                    [x for x in all_ig if x["attribution"] > 0],
                    key=lambda x: x["attribution"],
                    reverse=True,
                )[:top_k]
                top_real = sorted(
                    [x for x in all_ig if x["attribution"] < 0],
                    key=lambda x: x["attribution"],
                )[:top_k]

                lime_head_fmt = (
                    self._format_token_list(lime_head["attributions"], score_key="weight")
                    if lime_head is not None
                    else None
                )
                lime_body_fmt = (
                    self._format_token_list(lime_body["attributions"], score_key="weight")
                    if lime_body is not None
                    else None
                )
                pred_class = ig_result["predicted_class"]
                decision = ig_result["decision"]
                fake_prob = ig_result["fake_probability"]
                real_prob = ig_result["real_probability"]
                html_vis = ig_result.get("visualization_html")
            else:
                # Pure LIME
                headline_attrs = self._format_token_list(lime_head["attributions"], score_key="weight")
                body_attrs = self._format_token_list(lime_body["attributions"], score_key="weight")
                all_lime = headline_attrs + body_attrs
                top_fake = sorted(
                    [x for x in all_lime if x["attribution"] > 0],
                    key=lambda x: x["attribution"],
                    reverse=True,
                )[:top_k]
                top_real = sorted(
                    [x for x in all_lime if x["attribution"] < 0],
                    key=lambda x: x["attribution"],
                )[:top_k]
                probs = self._lime_explainer.predict_proba_fn([title], [body])[0]
                real_prob = round(float(probs[0]), 4)
                fake_prob = round(float(probs[1]), 4)
                pred_class = "FAKE" if fake_prob >= settings.DECISION_THRESHOLD else "REAL"
                decision = _decision_category(fake_prob)
                lime_head_fmt = headline_attrs
                lime_body_fmt = body_attrs
                html_vis = None

            response = {
                "explanation_method": method_clean,
                "model_key": model_key,
                "predicted_class": pred_class,
                "decision": decision,
                "fake_probability": fake_prob,
                "real_probability": real_prob,
                "headline_attributions": headline_attrs,
                "body_attributions": body_attrs,
                "top_fake_pushing_tokens": top_fake,
                "top_real_pushing_tokens": top_real,
                "lime_headline_attributions": lime_head_fmt,
                "lime_body_attributions": lime_body_fmt,
                "n_steps": n_steps if ig_result is not None else None,
                "explanation_latency_ms": round(latency_ms, 2),
                "checkpoint_warning": ckpt_warn,
                "html_visualization": html_vis,
            }

            self._store_cache(cache_key, response)
            return response

        except Exception as e:
            logger.error(f"Explanation execution failed: {e}", exc_info=True)
            raise ExplanationFailedException(
                f"Failed to compute {method_clean} explanation: {str(e)}"
            )

    def _store_cache(self, cache_key: str, response: Dict[str, Any]) -> None:
        if len(self._cache) >= 100:
            self._cache.pop(next(iter(self._cache)))
        self._cache[cache_key] = response


# Singleton service instance
explanation_service = ExplanationService()
