"""Unit tests for Decision Threshold Optimization."""

import numpy as np

from fraudspotter.evaluation.threshold import ThresholdOptimizer


def test_threshold_optimizer_sweep():
    rng = np.random.default_rng(42)
    n = 200
    y_true = rng.integers(0, 2, size=n)
    probs_fake = np.clip(y_true * 0.8 + rng.uniform(-0.1, 0.2, size=n), 0.0, 1.0)

    thresholds = np.linspace(0.1, 0.9, 17)
    optimizer = ThresholdOptimizer(thresholds=thresholds)
    records = optimizer.sweep(y_true, probs_fake)

    assert len(records) == 17
    for r in records:
        assert "threshold" in r
        assert "macro_f1" in r
        assert "fake_precision" in r
        assert "fake_recall" in r


def test_find_optimal_thresholds():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    probs_fake = np.array([0.1, 0.2, 0.3, 0.6, 0.8, 0.9])

    optimizer = ThresholdOptimizer()
    optimal = optimizer.find_optimal_thresholds(y_true, probs_fake)

    assert "primary_macro_f1" in optimal
    assert "best_fake_f1" in optimal
    assert "high_fake_precision_95" in optimal
    assert "high_fake_recall_95" in optimal
    assert "review_margin" in optimal

    best = optimal["primary_macro_f1"]
    assert 0.1 <= best["threshold"] <= 0.9
    assert best["macro_f1"] == 1.0
