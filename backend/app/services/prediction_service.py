"""
Prediction Service for FraudSpotter FastAPI Backend.
Supports all 4 canonical FraudSpotter models via ModelRegistry:
  - onnx_int8 (DistilBERT-256 ONNX INT8 — primary default)
  - linear_svm (LinearSVC Word+Char TF-IDF)
  - logistic_word_char (Logistic Regression Word+Char TF-IDF)
  - naive_bayes (Multinomial Naive Bayes Word TF-IDF)
"""

import time
from typing import Any, Dict, List, Optional

from backend.app.config import settings
from backend.app.core.exceptions import ModelNotLoadedException
from backend.app.core.logging import get_logger
from fraudspotter.inference.inference_config import InferenceConfig
from fraudspotter.inference.model_registry import ModelRegistry
from fraudspotter.inference.predictor import FraudSpotterPredictor

logger = get_logger("fraudspotter.prediction_service")

CANONICAL_COMPARE_KEYS = [
    "onnx_int8",
    "linear_svm",
    "logistic_word_char",
    "naive_bayes",
]


class PredictionService:
    """Manages model lifecycle, caching, and multi-model prediction execution."""

    def __init__(self):
        self.predictor: Optional[FraudSpotterPredictor] = None
        self.active_runtime: str = settings.MODEL_RUNTIME
        self.config: Optional[InferenceConfig] = None
        self._predictors: Dict[str, FraudSpotterPredictor] = {}
        self.distilbert_health: Dict[str, Any] = ModelRegistry.check_distilbert_checkpoint_health()
        self._initialize_predictor()

    def _build_base_config(self) -> InferenceConfig:
        return InferenceConfig(
            sequence_length=settings.SEQUENCE_LENGTH,
            temperature=settings.TEMPERATURE,
            decision_threshold=settings.DECISION_THRESHOLD,
            review_margin=settings.REVIEW_MARGIN,
        )

    def _initialize_predictor(self) -> None:
        """Load the primary production predictor model once on startup."""
        logger.info(f"Initializing prediction service with runtime: '{self.active_runtime}'...")
        try:
            self.config = self._build_base_config()
            self.predictor = ModelRegistry.get_predictor(
                runtime_key=self.active_runtime,
                config=self.config,
                intra_op_threads=settings.INTRA_OP_THREADS,
            )
            # Sync active_runtime to the engine that actually loaded (handles fallback cleanly)
            actual_backend = self.predictor.config.backend
            actual_precision = self.predictor.config.precision
            if actual_backend == "onnxruntime":
                self.active_runtime = "onnx_int8" if actual_precision == "int8" else "onnx_fp32"
            elif actual_backend == "pytorch":
                self.active_runtime = "pytorch_fp32"
            self._predictors[self.active_runtime] = self.predictor
            logger.info(
                f"[PASS] Model successfully initialized with runtime '{self.active_runtime}'."
            )
        except Exception as e:
            logger.error(
                f"Failed to load preferred runtime '{self.active_runtime}': {e}. Attempting fallback..."
            )
            try:
                self.active_runtime = settings.FALLBACK_RUNTIME
                self.predictor = ModelRegistry.get_predictor(
                    runtime_key=self.active_runtime,
                    config=self._build_base_config(),
                    intra_op_threads=settings.INTRA_OP_THREADS,
                )
                self._predictors[self.active_runtime] = self.predictor
                logger.info(
                    f"[PASS] Fallback runtime '{self.active_runtime}' initialized successfully."
                )
            except Exception as e_fallback:
                logger.critical(
                    f"Critical: Failed to initialize any inference runtime: {e_fallback}"
                )
                self.predictor = None

    def get_predictor_for(self, model_key: Optional[str] = None) -> FraudSpotterPredictor:
        """Return cached predictor for model_key (loading lazily if needed)."""
        key = (model_key or self.active_runtime).lower().strip()
        if key in self._predictors and self._predictors[key]._engine is not None:
            return self._predictors[key]

        if key not in ModelRegistry.RUNTIMES:
            raise ValueError(
                f"Unsupported model_id '{key}'. Supported: {list(ModelRegistry.RUNTIMES.keys())}"
            )

        pred = ModelRegistry.get_predictor(
            runtime_key=key,
            config=self._build_base_config(),
            intra_op_threads=settings.INTRA_OP_THREADS,
        )
        if pred._engine is None:
            raise ModelNotLoadedException(f"Model artifact for '{key}' is not available locally.")
        self._predictors[key] = pred
        return pred

    def is_ready(self) -> bool:
        return self.predictor is not None and self.predictor._engine is not None

    def available_model_keys(self) -> List[str]:
        return [r["runtime_key"] for r in ModelRegistry.list_runtimes() if r["is_available"]]

    def _checkpoint_warning_for(self, model_key: str) -> Optional[str]:
        if model_key in ("onnx_int8", "onnx_fp32", "pytorch_fp32") and not self.distilbert_health.get(
            "is_fine_tuned", False
        ):
            return self.distilbert_health.get("detail")
        return None

    def predict_single(
        self, title: str, body: str, model_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Classify a single news article with selected model and calibrated timing."""
        key = (model_id or self.active_runtime).lower().strip()
        predictor = self.get_predictor_for(key)

        start_time = time.perf_counter()
        raw_result = predictor.predict(title=title, body=body)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        raw_result["inference_latency_ms"] = round(latency_ms, 2)
        raw_result["runtime"] = predictor.config.backend
        raw_result["precision"] = predictor.config.precision
        raw_result["model_key"] = key
        raw_result["checkpoint_warning"] = self._checkpoint_warning_for(key)
        return raw_result

    def predict_compare_all(self, title: str, body: str) -> Dict[str, Any]:
        """Run all 4 canonical FraudSpotter models on the same article for consensus comparison."""
        items = []
        fake_votes = 0
        real_votes = 0
        trained_fake_votes = 0
        trained_real_votes = 0

        for key in CANONICAL_COMPARE_KEYS:
            meta = ModelRegistry.RUNTIMES.get(key, {})
            try:
                pred = self.get_predictor_for(key)
                t0 = time.perf_counter()
                res = pred.predict(title=title, body=body)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                is_transformer = meta.get("family") == "Transformer"
                ckpt_status = (
                    self.distilbert_health.get("status", "unknown")
                    if is_transformer
                    else "trained_local"
                )
                if res["predicted_label"] == 1:
                    fake_votes += 1
                    if ckpt_status in ("trained_local", "fine_tuned"):
                        trained_fake_votes += 1
                else:
                    real_votes += 1
                    if ckpt_status in ("trained_local", "fine_tuned"):
                        trained_real_votes += 1

                items.append(
                    {
                        "model_key": key,
                        "display_name": meta.get("name", key),
                        "family": meta.get("family", "Model"),
                        "predicted_label": res["predicted_label"],
                        "predicted_class": res["predicted_class"],
                        "decision": res["decision"],
                        "fake_probability": res["fake_probability"],
                        "real_probability": res["real_probability"],
                        "inference_latency_ms": round(lat_ms, 2),
                        "checkpoint_status": ckpt_status,
                    }
                )
            except Exception as e:
                logger.warning(f"Skipping model '{key}' in comparison: {e}")

        consensus = (
            "FAKE" if fake_votes > real_votes else ("REAL" if real_votes > fake_votes else "SPLIT")
        )
        trained_consensus = (
            "FAKE"
            if trained_fake_votes > trained_real_votes
            else ("REAL" if trained_real_votes > trained_fake_votes else "SPLIT")
        )
        return {
            "models": items,
            "consensus_class": consensus,
            "fake_votes": fake_votes,
            "real_votes": real_votes,
            "total_models": len(items),
            "trained_consensus_class": trained_consensus,
            "distilbert_checkpoint_warning": self._checkpoint_warning_for("onnx_int8"),
        }

    def predict_batch(
        self, articles: List[Dict[str, Any]], model_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Classify a batch of news articles."""
        key = (model_id or self.active_runtime).lower().strip()
        predictor = self.get_predictor_for(key)

        start_time = time.perf_counter()
        titles = [a.get("title", "") for a in articles]
        bodies = [a.get("body", "") for a in articles]

        raw_results = predictor.predict_batch((titles, bodies))
        total_latency_ms = (time.perf_counter() - start_time) * 1000.0
        avg_latency_per_sample = total_latency_ms / len(articles) if articles else 0.0

        formatted_results = []
        for idx, r in enumerate(raw_results):
            art_id = articles[idx].get("id") or str(idx)
            formatted_results.append(
                {
                    "id": art_id,
                    "predicted_label": r["predicted_label"],
                    "predicted_class": r["predicted_class"],
                    "decision": r["decision"],
                    "fake_probability": r["fake_probability"],
                    "real_probability": r["real_probability"],
                    "threshold": r["threshold"],
                    "inference_latency_ms": round(avg_latency_per_sample, 2),
                }
            )

        return {
            "total_articles": len(articles),
            "successful_predictions": len(formatted_results),
            "batch_latency_ms": round(total_latency_ms, 2),
            "results": formatted_results,
        }


# Singleton service instance
prediction_service = PredictionService()
