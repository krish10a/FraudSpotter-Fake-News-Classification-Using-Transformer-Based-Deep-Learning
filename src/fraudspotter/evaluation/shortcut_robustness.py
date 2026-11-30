"""
Shortcut Robustness Evaluation Module for FraudSpotter.

Measures model dependency on publisher, photo attribution, and scraping shortcuts:
  - Condition R1: Original title + body
  - Condition R2: Conservatively masked title + body (Level 1)
  - Condition R3: Aggressively masked title + body (Level 2)

Computes classification metrics, probability metrics (ROC-AUC, PR-AUC, Brier, ECE),
and prediction sensitivity (agreement, flip rate, probability drift).
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np

from fraudspotter.evaluation.metrics import compute_classification_metrics


@dataclass
class SensitivityMetrics:
    """Detailed prediction drift and sensitivity metrics between two conditions."""

    agreement_pct: float
    flip_pct: float
    total_flips: int
    fake_to_real_flips: int
    fake_to_real_pct: float
    real_to_fake_flips: int
    real_to_fake_pct: float
    mean_abs_prob_change: float
    median_abs_prob_change: float
    p95_abs_prob_change: float


def compute_prediction_sensitivity(
    y_pred_base: np.ndarray,
    y_pred_pert: np.ndarray,
    y_prob_base: Optional[np.ndarray] = None,
    y_prob_pert: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute sensitivity and flip metrics between baseline (original) and perturbed (masked) outputs.

    Labels:
      0 = REAL
      1 = FAKE
    """
    base_preds = np.asarray(y_pred_base, dtype=int)
    pert_preds = np.asarray(y_pred_pert, dtype=int)
    n = len(base_preds)
    if n == 0:
        return {}

    agreed = base_preds == pert_preds
    agreement_pct = float(np.mean(agreed) * 100.0)
    flip_pct = float(100.0 - agreement_pct)
    total_flips = int(np.sum(~agreed))

    # Flips FAKE(1) -> REAL(0)
    fake_to_real = (base_preds == 1) & (pert_preds == 0)
    fake_to_real_count = int(np.sum(fake_to_real))
    fake_to_real_pct = float((fake_to_real_count / n) * 100.0)

    # Flips REAL(0) -> FAKE(1)
    real_to_fake = (base_preds == 0) & (pert_preds == 1)
    real_to_fake_count = int(np.sum(real_to_fake))
    real_to_fake_pct = float((real_to_fake_count / n) * 100.0)

    mean_prob_delta = 0.0
    median_prob_delta = 0.0
    p95_prob_delta = 0.0

    if y_prob_base is not None and y_prob_pert is not None:
        p_base = np.asarray(y_prob_base, dtype=float)
        p_pert = np.asarray(y_prob_pert, dtype=float)

        if p_base.ndim == 2 and p_base.shape[1] > 1:
            p_base = p_base[:, 1]
        if p_pert.ndim == 2 and p_pert.shape[1] > 1:
            p_pert = p_pert[:, 1]

        abs_diff = np.abs(p_pert - p_base)
        mean_prob_delta = float(np.mean(abs_diff))
        median_prob_delta = float(np.median(abs_diff))
        p95_prob_delta = float(np.percentile(abs_diff, 95))

    sensitivity = SensitivityMetrics(
        agreement_pct=agreement_pct,
        flip_pct=flip_pct,
        total_flips=total_flips,
        fake_to_real_flips=fake_to_real_count,
        fake_to_real_pct=fake_to_real_pct,
        real_to_fake_flips=real_to_fake_count,
        real_to_fake_pct=real_to_fake_pct,
        mean_abs_prob_change=mean_prob_delta,
        median_abs_prob_change=median_prob_delta,
        p95_abs_prob_change=p95_prob_delta,
    )
    return asdict(sensitivity)


class ShortcutRobustnessEvaluator:
    """Evaluates model performance across original and masked input conditions."""

    def __init__(self, y_true: np.ndarray) -> None:
        self.y_true = np.asarray(y_true, dtype=int)

    def evaluate_condition(
        self,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Compute standard classification and calibration metrics for a single condition."""
        return compute_classification_metrics(self.y_true, y_pred, y_prob)

    def evaluate_triplet(
        self,
        preds_r1: np.ndarray,
        probs_r1: Optional[np.ndarray],
        preds_r2: np.ndarray,
        probs_r2: Optional[np.ndarray],
        preds_r3: Optional[np.ndarray] = None,
        probs_r3: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate full robustness triplet:
          - R1 (Original)
          - R2 (Conservative Level 1)
          - R3 (Aggressive Level 2, optional)
        along with sensitivity metrics from R1 -> R2 and R1 -> R3.
        """
        metrics_r1 = self.evaluate_condition(preds_r1, probs_r1)
        metrics_r2 = self.evaluate_condition(preds_r2, probs_r2)
        sensitivity_r1_r2 = compute_prediction_sensitivity(preds_r1, preds_r2, probs_r1, probs_r2)

        results: Dict[str, Any] = {
            "R1_original": metrics_r1,
            "R2_conservative_masked": metrics_r2,
            "sensitivity_R1_to_R2": sensitivity_r1_r2,
        }

        if preds_r3 is not None:
            metrics_r3 = self.evaluate_condition(preds_r3, probs_r3)
            sensitivity_r1_r3 = compute_prediction_sensitivity(
                preds_r1, preds_r3, probs_r1, probs_r3
            )
            results["R3_aggressive_masked"] = metrics_r3
            results["sensitivity_R1_to_R3"] = sensitivity_r1_r3

        return results
