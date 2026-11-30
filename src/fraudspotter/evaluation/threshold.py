"""
Decision threshold optimization and sensitivity analysis module for FraudSpotter.

Sweeps classification thresholds across the validation partition to find:
  1. Primary threshold maximizing Macro-F1 (with deterministic tie-breaking).
  2. Diagnostic threshold maximizing FAKE-F1.
  3. Diagnostic threshold achieving FAKE Precision >= 0.95.
  4. Diagnostic threshold achieving FAKE Recall >= 0.95.
  5. Calibrated decision margin for the 'NEEDS_REVIEW' classification rule.
"""

from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


class ThresholdOptimizer:
    """Evaluates and selects optimal decision thresholds on validation probabilities."""

    def __init__(self, thresholds: Optional[np.ndarray] = None):
        if thresholds is None:
            self.thresholds = np.arange(0.10, 0.901, 0.005)
        else:
            self.thresholds = np.asarray(thresholds, dtype=float)

    def sweep(self, y_true: np.ndarray, y_prob_fake: np.ndarray) -> List[Dict[str, Any]]:
        """Sweep candidate thresholds across validation probabilities (Class 1 = FAKE)."""
        y_true = np.asarray(y_true, dtype=int)
        y_prob = np.asarray(y_prob_fake, dtype=float)
        if y_prob.ndim == 2:
            y_prob = y_prob[:, 1]

        records = []
        for thresh in self.thresholds:
            t = float(thresh)
            y_pred = (y_prob >= t).astype(int)

            macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
            acc = float(accuracy_score(y_true, y_pred))

            prec = precision_score(y_true, y_pred, average=None, zero_division=0)
            rec = recall_score(y_true, y_pred, average=None, zero_division=0)
            f1s = f1_score(y_true, y_pred, average=None, zero_division=0)

            # Class 0 = REAL, Class 1 = FAKE
            real_prec = float(prec[0]) if len(prec) > 0 else 0.0
            real_rec = float(rec[0]) if len(rec) > 0 else 0.0
            real_f1 = float(f1s[0]) if len(f1s) > 0 else 0.0

            fake_prec = float(prec[1]) if len(prec) > 1 else 0.0
            fake_rec = float(rec[1]) if len(rec) > 1 else 0.0
            fake_f1 = float(f1s[1]) if len(f1s) > 1 else 0.0

            cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()

            records.append(
                {
                    "threshold": round(t, 4),
                    "macro_f1": macro_f1,
                    "accuracy": acc,
                    "fake_precision": fake_prec,
                    "fake_recall": fake_rec,
                    "fake_f1": fake_f1,
                    "real_precision": real_prec,
                    "real_recall": real_rec,
                    "real_f1": real_f1,
                    "true_real": int(tn),
                    "false_fake": int(fp),
                    "false_real": int(fn),
                    "true_fake": int(tp),
                }
            )

        return records

    def find_optimal_thresholds(
        self, y_true: np.ndarray, y_prob_fake: np.ndarray
    ) -> Dict[str, Any]:
        """Identify key operational thresholds based on validation sweep."""
        records = self.sweep(y_true, y_prob_fake)
        if not records:
            raise ValueError("Empty sweep records.")

        # 1. Optimal Macro-F1 threshold (primary criterion, deterministic tie-breaking closest to 0.50)
        max_macro_f1 = max(r["macro_f1"] for r in records)
        candidates = [r for r in records if np.isclose(r["macro_f1"], max_macro_f1, atol=1e-6)]
        primary = min(candidates, key=lambda r: abs(r["threshold"] - 0.50))

        # 2. Optimal FAKE-F1 threshold
        max_fake_f1 = max(r["fake_f1"] for r in records)
        cand_fake = [r for r in records if np.isclose(r["fake_f1"], max_fake_f1, atol=1e-6)]
        best_fake = min(cand_fake, key=lambda r: abs(r["threshold"] - 0.50))

        # 3. High Precision threshold (Fake Precision >= 0.95 with max Fake Recall)
        prec_95 = [r for r in records if r["fake_precision"] >= 0.95]
        high_prec = (
            max(prec_95, key=lambda r: (r["fake_recall"], -abs(r["threshold"] - 0.50)))
            if prec_95
            else None
        )

        # 4. High Recall threshold (Fake Recall >= 0.95 with max Fake Precision)
        rec_95 = [r for r in records if r["fake_recall"] >= 0.95]
        high_rec = (
            max(rec_95, key=lambda r: (r["fake_precision"], -abs(r["threshold"] - 0.50)))
            if rec_95
            else None
        )

        # 5. Calibrated NEEDS_REVIEW margin:
        # Define review band as threshold +/- 0.05 (or calibrated uncertainty region)
        review_margin = 0.05

        return {
            "primary_macro_f1": primary,
            "best_fake_f1": best_fake,
            "high_fake_precision_95": high_prec,
            "high_fake_recall_95": high_rec,
            "review_margin": review_margin,
            "all_threshold_records": records,
        }
