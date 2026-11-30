"""
Unit tests for Bootstrap Comparison and McNemar's Test module.
"""

import numpy as np

from fraudspotter.evaluation.bootstrap_comparison import (
    compute_mcnemar_test,
    paired_bootstrap_test,
)


def test_mcnemar_identical_predictions():
    y_true = np.array([1, 0, 1, 0])
    y_pred_a = np.array([1, 0, 1, 0])
    y_pred_b = np.array([1, 0, 1, 0])

    stat, p_val = compute_mcnemar_test(y_true, y_pred_a, y_pred_b)
    assert stat == 0.0
    assert p_val == 1.0


def test_paired_bootstrap_test():
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=200)
    # Model A: 90% accuracy
    y_pred_a = y_true.copy()
    flip_a = rng.choice(200, size=20, replace=False)
    y_pred_a[flip_a] = 1 - y_pred_a[flip_a]

    # Model B: 70% accuracy
    y_pred_b = y_true.copy()
    flip_b = rng.choice(200, size=60, replace=False)
    y_pred_b[flip_b] = 1 - y_pred_b[flip_b]

    res = paired_bootstrap_test(
        y_true=y_true,
        y_pred_a=y_pred_a,
        y_pred_b=y_pred_b,
        n_resamples=500,
        random_seed=42,
    )

    assert res["observed_difference"] > 0
    assert res["includes_zero"] is False
    assert res["ci_lower"] > 0
    assert res["empirical_p_value"] < 0.05
