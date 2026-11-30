"""
Probability calibration module for FraudSpotter.

Provides:
  - Brier score calculation
  - Expected Calibration Error (ECE) with documented 15 uniform bins
  - Log loss computation
  - TemperatureScaler with bounded NLL optimization for logits
  - Reliability diagram generation
"""

from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.metrics import brier_score_loss, log_loss


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Calculate the Brier score for probabilistic predictions."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_prob.ndim == 2:
        y_prob = y_prob[:, 1]
    return float(brier_score_loss(y_true, y_prob))


def compute_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Calculate the binary log loss (cross-entropy) for probabilistic predictions."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_prob.ndim == 2:
        y_prob = y_prob[:, 1]
    # Clip to avoid log(0)
    eps = 1e-15
    y_prob = np.clip(y_prob, eps, 1.0 - eps)
    return float(log_loss(y_true, y_prob))


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> Tuple[float, Dict[str, List[Any]]]:
    """Compute Expected Calibration Error (ECE) and reliability bin statistics.

    Uses uniform confidence binning in [0, 1].
    Reports observation count, accuracy, and mean confidence per bin.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    if y_prob.ndim == 2:
        confidences = np.max(y_prob, axis=1)
        predictions = np.argmax(y_prob, axis=1)
    else:
        confidences = np.where(y_prob >= 0.5, y_prob, 1.0 - y_prob)
        predictions = (y_prob >= 0.5).astype(int)

    accuracies = predictions == y_true
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats: Dict[str, List[Any]] = {
        "bin_lower": [],
        "bin_upper": [],
        "bin_accuracies": [],
        "bin_confidences": [],
        "bin_counts": [],
    }

    n_samples = len(y_true)

    for i in range(n_bins):
        bin_lower = float(bin_boundaries[i])
        bin_upper = float(bin_boundaries[i + 1])
        bin_stats["bin_lower"].append(bin_lower)
        bin_stats["bin_upper"].append(bin_upper)

        if i == n_bins - 1:
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences >= bin_lower) & (confidences < bin_upper)

        bin_count = int(np.sum(in_bin))
        bin_stats["bin_counts"].append(bin_count)

        if bin_count > 0:
            bin_acc = float(np.mean(accuracies[in_bin]))
            bin_conf = float(np.mean(confidences[in_bin]))
            ece += (bin_count / n_samples) * np.abs(bin_acc - bin_conf)

            bin_stats["bin_accuracies"].append(bin_acc)
            bin_stats["bin_confidences"].append(bin_conf)
        else:
            bin_stats["bin_accuracies"].append(0.0)
            bin_stats["bin_confidences"].append(0.0)

    return float(ece), bin_stats


class TemperatureScaler:
    """Post-hoc probability calibration using Temperature Scaling on logits.

    Learns a single scalar temperature T > 0 on validation logits minimizing NLL.
    Does not alter model weights or rank order of predictions.
    """

    def __init__(self, temperature: float = 1.0):
        self.temperature = float(temperature)
        self.is_fitted = False

    def fit(self, logits: np.ndarray, y_true: np.ndarray) -> "TemperatureScaler":
        """Optimize temperature T > 0 on validation logits and binary labels."""
        logits = np.asarray(logits, dtype=float)
        y_true = np.asarray(y_true, dtype=int)

        if logits.ndim != 2 or logits.shape[1] != 2:
            raise ValueError(f"Expected 2-class logits with shape (N, 2), got {logits.shape}")

        def nll_objective(t: float) -> float:
            scaled_logits = logits / t
            log_probs = scaled_logits - logsumexp(scaled_logits, axis=1, keepdims=True)
            # Negative log likelihood: -sum(log p(y_i))
            nll = -np.mean(log_probs[np.arange(len(y_true)), y_true])
            return float(nll)

        res = minimize_scalar(nll_objective, bounds=(0.05, 10.0), method="bounded")
        self.temperature = float(res.x)
        self.is_fitted = True
        return self

    def scale_logits(self, logits: np.ndarray) -> np.ndarray:
        """Divide logits by temperature."""
        logits = np.asarray(logits, dtype=float)
        return logits / self.temperature

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Apply temperature scaling to logits and return calibrated probabilities."""
        scaled_logits = self.scale_logits(logits)
        return softmax(scaled_logits, axis=1)


def plot_reliability_diagram(
    bin_stats: Dict[str, List[Any]],
    title: str,
    output_path: str,
    ece: Optional[float] = None,
) -> None:
    """Generate high-resolution reliability diagram with ideal diagonal and sample counts."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7, 7), dpi=300, sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    n_bins = len(bin_stats["bin_counts"])
    bin_centers = [
        (bin_stats["bin_lower"][i] + bin_stats["bin_upper"][i]) / 2.0 for i in range(n_bins)
    ]
    accuracies = bin_stats["bin_accuracies"]
    counts = bin_stats["bin_counts"]

    # Filter out empty bins for line plotting
    active_idx = [i for i in range(n_bins) if counts[i] > 0]
    active_centers = [bin_centers[i] for i in active_idx]
    active_accs = [accuracies[i] for i in active_idx]

    # Upper panel: Reliability diagram
    ax1.plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
    ax1.bar(
        active_centers,
        active_accs,
        width=1.0 / n_bins,
        alpha=0.6,
        color="#2b5c8f",
        edgecolor="#1f3b5c",
        label="Model Accuracy",
    )
    ax1.set_ylabel("Empirical Accuracy", fontsize=11, fontweight="bold")
    subtitle = f" (ECE = {ece:.4f})" if ece is not None else ""
    ax1.set_title(f"{title}{subtitle}", fontsize=12, fontweight="bold")
    ax1.set_ylim([0.0, 1.05])
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Lower panel: Observation counts per bin
    ax2.bar(
        bin_centers, counts, width=1.0 / n_bins, color="#e6550d", alpha=0.7, edgecolor="#8c2d04"
    )
    ax2.set_xlabel("Confidence Bin", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Count", fontsize=10, fontweight="bold")
    ax2.set_yscale("log")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
