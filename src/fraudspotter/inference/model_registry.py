"""
Model Registry and Runtime Selection for FraudSpotter.

Manages all 4 canonical model families and inference runtimes:
  - onnx_int8: Optimized Dynamic INT8 ONNX DistilBERT (Production Default)
  - onnx_fp32: Full-precision FP32 ONNX DistilBERT
  - pytorch_fp32: PyTorch FP32 DistilBERT checkpoint (Captum/LIME reference)
  - linear_svm: LinearSVC with Word + Char TF-IDF
  - logistic_word_char: Logistic Regression with Word + Char TF-IDF
  - naive_bayes: Multinomial Naive Bayes with Word TF-IDF
"""

import importlib.util
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

from fraudspotter.inference.inference_config import InferenceConfig
from fraudspotter.inference.predictor import FraudSpotterPredictor

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


class ModelRegistry:
    """Central registry for available model runtimes, artifacts, and configuration."""

    RUNTIMES = {
        "onnx_int8": {
            "name": "DistilBERT-256 (ONNX INT8)",
            "family": "Transformer",
            "backend": "onnxruntime",
            "precision": "int8",
            "path": REPO_ROOT / "artifacts/onnx/distilbert_seq256_int8/model_int8.onnx",
            "tokenizer": REPO_ROOT / "artifacts/onnx/distilbert_seq256_int8",
            "is_default": True,
            "val_macro_f1": 0.9924,
            "description": "Dynamic INT8 quantized DistilBERT (64.3 MB, ~52.6 ms latency, Platt T=1.2715)",
        },
        "onnx_fp32": {
            "name": "DistilBERT-256 (ONNX FP32)",
            "family": "Transformer",
            "backend": "onnxruntime",
            "precision": "fp32",
            "path": REPO_ROOT / "artifacts/onnx/distilbert_seq256_fp32/model.onnx",
            "tokenizer": REPO_ROOT / "artifacts/onnx/distilbert_seq256_fp32",
            "is_default": False,
            "val_macro_f1": 0.9924,
            "description": "Full-precision FP32 ONNX graph (255.6 MB, exact parity with PyTorch)",
        },
        "pytorch_fp32": {
            "name": "DistilBERT-256 (PyTorch FP32)",
            "family": "Transformer",
            "backend": "pytorch",
            "precision": "fp32",
            "path": REPO_ROOT / "artifacts/models/distilbert/best_model",
            "tokenizer": REPO_ROOT / "artifacts/models/distilbert/best_model",
            "is_default": False,
            "val_macro_f1": 0.9924,
            "description": "PyTorch DistilBERT reference checkpoint (used for Captum IG & LIME)",
        },
        "linear_svm": {
            "name": "Linear SVM (Word + Char TF-IDF)",
            "family": "Classical ML",
            "backend": "sklearn",
            "precision": "tfidf_fp32",
            "path": REPO_ROOT / "artifacts/models/classical/linear_svm/pipeline.joblib",
            "tokenizer": None,
            "is_default": False,
            "val_macro_f1": 0.9881,
            "description": "LinearSVC (C=2.0, 150k Word+Char n-grams, ~0.8 ms latency)",
        },
        "logistic_word_char": {
            "name": "Logistic Regression (Word + Char TF-IDF)",
            "family": "Classical ML",
            "backend": "sklearn",
            "precision": "tfidf_fp32",
            "path": REPO_ROOT / "artifacts/models/classical/logistic_word_char/pipeline.joblib",
            "tokenizer": None,
            "is_default": False,
            "val_macro_f1": 0.9847,
            "description": "Logistic Regression (C=4.0, lbfgs, 150k n-grams, interpretable weights)",
        },
        "naive_bayes": {
            "name": "Multinomial Naive Bayes (Word TF-IDF)",
            "family": "Classical ML",
            "backend": "sklearn",
            "precision": "tfidf_fp32",
            "path": REPO_ROOT / "artifacts/models/classical/naive_bayes/pipeline.joblib",
            "tokenizer": None,
            "is_default": False,
            "val_macro_f1": 0.8926,
            "description": "MultinomialNB (alpha=0.01, 100k word 1-2 grams, ~0.12 ms latency)",
        },
    }

    @classmethod
    def check_distilbert_checkpoint_health(cls) -> Dict[str, Any]:
        """Inspect whether local DistilBERT PyTorch head has non-zero trained bias weights."""
        pt_dir = Path(cls.RUNTIMES["pytorch_fp32"]["path"])
        weights_file = pt_dir / "model.safetensors"
        if not weights_file.exists():
            return {"status": "missing", "is_fine_tuned": False, "detail": "PyTorch checkpoint missing."}
        try:
            from safetensors import safe_open

            with safe_open(str(weights_file), framework="pt") as f:
                if "classifier.bias" in f.keys():
                    bias = f.get_tensor("classifier.bias")
                    bias_max = float(bias.abs().max().item())
                    if bias_max < 1e-6:
                        return {
                            "status": "unfinetuned_head",
                            "is_fine_tuned": False,
                            "detail": (
                                "Local DistilBERT checkpoint has zero classifier bias (pre-fine-tune base head). "
                                "Colab fine-tuned weights must be synced locally for production transformer accuracy; "
                                "classical models (Linear SVM, Logistic Regression, Naive Bayes) are fully trained locally."
                            ),
                        }
            return {"status": "fine_tuned", "is_fine_tuned": True, "detail": "Fine-tuned weights verified."}
        except Exception as e:
            return {"status": "unknown", "is_fine_tuned": False, "detail": str(e)}

    @classmethod
    def list_runtimes(cls) -> List[Dict[str, Any]]:
        """List all supported runtimes and their local availability."""
        db_health = cls.check_distilbert_checkpoint_health()
        records = []
        for key, info in cls.RUNTIMES.items():
            path_exists = Path(info["path"]).exists()
            records.append(
                {
                    "runtime_key": key,
                    "name": info["name"],
                    "family": info.get("family", "Transformer"),
                    "backend": info["backend"],
                    "precision": info["precision"],
                    "path": str(info["path"]),
                    "is_available": path_exists,
                    "is_default": info["is_default"],
                    "val_macro_f1": info.get("val_macro_f1"),
                    "checkpoint_status": db_health["status"] if info["family"] == "Transformer" else "trained_local",
                    "description": info["description"],
                }
            )
        return records

    @classmethod
    def get_predictor(
        cls,
        runtime_key: Optional[str] = None,
        config: Optional[InferenceConfig] = None,
        intra_op_threads: int = 4,
    ) -> FraudSpotterPredictor:
        """Instantiate a predictor engine for the specified runtime key."""
        target_key = (runtime_key or "onnx_int8").lower()
        if target_key not in cls.RUNTIMES:
            raise ValueError(
                f"Unknown runtime '{target_key}'. Supported: {list(cls.RUNTIMES.keys())}"
            )

        runtime_info = cls.RUNTIMES[target_key]
        model_path = Path(runtime_info["path"])

        # Fallback to PyTorch if onnxruntime package is unavailable in the active Python interpreter
        if runtime_info["backend"] == "onnxruntime" and importlib.util.find_spec("onnxruntime") is None:
            if Path(cls.RUNTIMES["pytorch_fp32"]["path"]).exists():
                warnings.warn(
                    "onnxruntime is not installed in the active Python interpreter; falling back to pytorch_fp32. "
                    "For ONNX INT8, launch with .venv\\Scripts\\python.exe -m uvicorn backend.app.main:app",
                    RuntimeWarning,
                    stacklevel=2,
                )
                target_key = "pytorch_fp32"
                runtime_info = cls.RUNTIMES["pytorch_fp32"]
                model_path = Path(runtime_info["path"])

        # Fallback to ONNX FP32 or PyTorch if INT8 is missing
        if not model_path.exists():
            if target_key == "onnx_int8" and Path(cls.RUNTIMES["onnx_fp32"]["path"]).exists():
                target_key = "onnx_fp32"
                runtime_info = cls.RUNTIMES["onnx_fp32"]
                model_path = Path(runtime_info["path"])
            elif target_key in ["onnx_int8", "onnx_fp32"] and Path(cls.RUNTIMES["pytorch_fp32"]["path"]).exists():
                target_key = "pytorch_fp32"
                runtime_info = cls.RUNTIMES["pytorch_fp32"]
                model_path = Path(runtime_info["path"])

        cfg = config or InferenceConfig()
        # Copy values cleanly without mutating caller's config unexpectedly when loading secondary models
        cfg_copy = InferenceConfig.from_dict(cfg.to_dict())
        cfg_copy.backend = runtime_info["backend"]
        cfg_copy.precision = runtime_info["precision"]
        if runtime_info.get("tokenizer"):
            cfg_copy.tokenizer_name = str(runtime_info["tokenizer"])

        if cfg_copy.backend == "onnxruntime":
            if cfg_copy.precision == "int8":
                cfg_copy.onnx_int8_path = str(model_path)
            else:
                cfg_copy.onnx_fp32_path = str(model_path)
        else:
            cfg_copy.model_name = target_key
            cfg_copy.model_path = str(model_path)

        return FraudSpotterPredictor(
            config=cfg_copy,
            model_path=model_path,
            backend=cfg_copy.backend,
            intra_op_threads=intra_op_threads,
        )
