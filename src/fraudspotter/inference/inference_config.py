"""
Inference configuration dataclass and persistence for FraudSpotter.

Stores frozen deployment parameters:
  - Sequence length & tokenization constraints
  - Positive/negative label mappings (REAL=0, FAKE=1)
  - Temperature scaling parameter
  - Decision threshold & NEEDS_REVIEW margin
  - Model paths, execution backend, and precision format
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class InferenceConfig:
    """Canonical inference configuration for production serving."""

    model_name: str = "distilbert/distilbert-base-uncased"
    sequence_length: int = 256
    positive_class: int = 1
    positive_class_name: str = "FAKE"
    negative_class: int = 0
    negative_class_name: str = "REAL"
    id2label: Dict[int, str] = field(default_factory=lambda: {0: "REAL", 1: "FAKE"})
    label2id: Dict[str, int] = field(default_factory=lambda: {"REAL": 0, "FAKE": 1})
    temperature: float = 1.0
    decision_threshold: float = 0.50
    review_margin: float = 0.05
    calibration_method: str = "temperature_scaling"
    backend: str = "onnxruntime"
    precision: str = "int8"
    model_path: Optional[str] = None
    onnx_fp32_path: Optional[str] = None
    onnx_int8_path: Optional[str] = None
    tokenizer_name: str = "distilbert-base-uncased"

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to serializable dictionary."""
        d = asdict(self)
        # Ensure int keys for id2label are strings in JSON
        d["id2label"] = {str(k): v for k, v in self.id2label.items()}
        return d

    @property
    def threshold(self) -> float:
        return self.decision_threshold

    @threshold.setter
    def threshold(self, val: float) -> None:
        self.decision_threshold = float(val)

    def save_json(self, path: Path | str) -> None:
        """Save configuration to JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def to_json(self, path: Path | str) -> None:
        """Alias for save_json."""
        self.save_json(path)

    @classmethod
    def load_json(cls, path: Path | str) -> "InferenceConfig":
        """Load configuration from JSON file."""
        p = Path(path)
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_json(cls, path: Path | str) -> "InferenceConfig":
        """Alias for load_json."""
        return cls.load_json(path)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InferenceConfig":
        """Reconstruct InferenceConfig from dictionary."""
        id2l = data.get("id2label", {"0": "REAL", "1": "FAKE"})
        parsed_id2l = {int(k): str(v) for k, v in id2l.items()}
        return cls(
            model_name=data.get("model_name", "distilbert/distilbert-base-uncased"),
            sequence_length=int(data.get("sequence_length", 256)),
            positive_class=int(data.get("positive_class", 1)),
            positive_class_name=data.get("positive_class_name", "FAKE"),
            negative_class=int(data.get("negative_class", 0)),
            negative_class_name=data.get("negative_class_name", "REAL"),
            id2label=parsed_id2l,
            label2id=data.get("label2id", {"REAL": 0, "FAKE": 1}),
            temperature=float(data.get("temperature", 1.0)),
            decision_threshold=float(data.get("decision_threshold", 0.50)),
            review_margin=float(data.get("review_margin", 0.05)),
            calibration_method=data.get("calibration_method", "temperature_scaling"),
            backend=data.get("backend", "onnxruntime"),
            precision=data.get("precision", "int8"),
            model_path=data.get("model_path"),
            onnx_fp32_path=data.get("onnx_fp32_path"),
            onnx_int8_path=data.get("onnx_int8_path"),
            tokenizer_name=data.get("tokenizer_name", "distilbert-base-uncased"),
        )
