"""
Statistical Testing and Bootstrap Comparison Module for FraudSpotter.

Implements paired bootstrap resampling (>=2,000 resamples) for rigorous
model comparison, difference confidence intervals, and McNemar's test.
Adheres to strict scientific standards: avoids overclaiming statistical significance
from raw metric deltas and explicitly qualifies validation-sample vs seed variance.
"""

from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score


@dataclass
class BootstrapResult:
    """Statistical summary of paired bootstrap hypothesis testing."""

    metric_name: str
    model_a_name: str
    model_b_name: str
    model_a_observed: float
    model_b_observed: float
    observed_difference: float  # model_a - model_b
    ci_lower: float
    ci_upper: float
    ci_level: float
    includes_zero: bool
    empirical_p_value: float
    n_resamples: int
    sample_size: int
    mcnemar_statistic: Optional[float]
    mcnemar_p_value: Optional[float]
    interpretation: str


def compute_mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
) -> Tuple[float, float]:
    """
    Compute McNemar's paired test with continuity correction:
      b = Model A correct, Model B incorrect
      c = Model A incorrect, Model B correct
      chi2 = (|b - c| - 1)^2 / (b + c)
    """
    correct_a = y_pred_a == y_true
    correct_b = y_pred_b == y_true

    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))

    if b + c == 0:
        return 0.0, 1.0

    stat = float((abs(b - c) - 1.0) ** 2 / (b + c))
    p_val = float(1.0 - stats.chi2.cdf(stat, df=1))
    return stat, p_val


def paired_bootstrap_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    metric_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    metric_name: str = "macro_f1",
    model_a_name: str = "Model_A",
    model_b_name: str = "Model_B",
    n_resamples: int = 2000,
    ci_level: float = 0.95,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Paired bootstrap hypothesis test comparing two models on identical test/val samples.
    Resamples record indices with replacement simultaneously for both models.
    """
    if metric_fn is None:

        def default_macro_f1(yt: np.ndarray, yp: np.ndarray) -> float:
            return float(f1_score(yt, yp, average="macro", zero_division=0))

        metric_fn = default_macro_f1

    y_true = np.asarray(y_true, dtype=int)
    y_pred_a = np.asarray(y_pred_a, dtype=int)
    y_pred_b = np.asarray(y_pred_b, dtype=int)
    n = len(y_true)

    obs_a = float(metric_fn(y_true, y_pred_a))
    obs_b = float(metric_fn(y_true, y_pred_b))
    obs_diff = float(obs_a - obs_b)

    rng = np.random.default_rng(random_seed)
    diffs = np.zeros(n_resamples, dtype=float)

    for i in range(n_resamples):
        indices = rng.integers(0, n, size=n)
        sub_true = y_true[indices]
        m_a = metric_fn(sub_true, y_pred_a[indices])
        m_b = metric_fn(sub_true, y_pred_b[indices])
        diffs[i] = m_a - m_b

    alpha = 1.0 - ci_level
    ci_lower = float(np.percentile(diffs, (alpha / 2.0) * 100.0))
    ci_upper = float(np.percentile(diffs, (1.0 - alpha / 2.0) * 100.0))

    includes_zero = bool(ci_lower <= 0.0 <= ci_upper)

    # Empirical two-tailed p-value
    if obs_diff > 0:
        p_val = float(2.0 * np.mean(diffs <= 0))
    elif obs_diff < 0:
        p_val = float(2.0 * np.mean(diffs >= 0))
    else:
        p_val = 1.0
    p_val = min(1.0, max(0.0, p_val))

    # McNemar's paired test
    mcn_stat, mcn_p = compute_mcnemar_test(y_true, y_pred_a, y_pred_b)

    # Clear scientific interpretation
    if includes_zero:
        interp = (
            f"The 95% bootstrap CI [{ci_lower:.4f}, {ci_upper:.4f}] includes zero "
            f"(p={p_val:.4f}). The difference between {model_a_name} and {model_b_name} "
            f"is NOT statistically distinguishable from random sample noise."
        )
    else:
        interp = (
            f"The 95% bootstrap CI [{ci_lower:.4f}, {ci_upper:.4f}] does not include zero "
            f"(p={p_val:.4f}). {model_a_name} demonstrates a statistically distinguishable "
            f"difference over {model_b_name} on this validation partition. (Note: describes "
            f"validation-sample uncertainty, not training seed variance)."
        )

    result = BootstrapResult(
        metric_name=metric_name,
        model_a_name=model_a_name,
        model_b_name=model_b_name,
        model_a_observed=round(obs_a, 4),
        model_b_observed=round(obs_b, 4),
        observed_difference=round(obs_diff, 4),
        ci_lower=round(ci_lower, 4),
        ci_upper=round(ci_upper, 4),
        ci_level=ci_level,
        includes_zero=includes_zero,
        empirical_p_value=round(p_val, 4),
        n_resamples=n_resamples,
        sample_size=n,
        mcnemar_statistic=round(mcn_stat, 4),
        mcnemar_p_value=round(mcn_p, 4),
        interpretation=interp,
    )
    return asdict(result)
