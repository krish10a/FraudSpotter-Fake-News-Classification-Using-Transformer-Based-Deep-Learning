"""Unit tests for Probability Calibration (Temperature Scaling, ECE, Brier Score)."""

import numpy as np

from fraudspotter.evaluation.calibration import (
    TemperatureScaler,
    compute_brier_score,
    compute_expected_calibration_error,
    compute_log_loss,
)


def test_temperature_scaler_optimization():
    rng = np.random.default_rng(42)
    n_samples = 500
    y_true = rng.integers(0, 2, size=n_samples)

    # Overconfident logits
    logits = np.zeros((n_samples, 2))
    for i in range(n_samples):
        if y_true[i] == 1:
            logits[i] = [0.0, 5.0 + rng.normal(0, 1)]
        else:
            logits[i] = [5.0 + rng.normal(0, 1), 0.0]

    scaler = TemperatureScaler(temperature=1.0)
    scaler.fit(logits, y_true)

    assert scaler.temperature > 0.05
    assert scaler.temperature < 10.0

    scaled_logits = scaler.scale_logits(logits)
    scaled_probs = scaler.predict_proba(logits)

    assert scaled_logits.shape == logits.shape
    assert scaled_probs.shape == logits.shape
    np.testing.assert_allclose(scaled_probs.sum(axis=1), 1.0, atol=1e-5)


def test_ece_computation():
    y_true = np.array([0, 0, 1, 1])
    probs = np.array(
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.1, 0.9],
        ]
    )

    ece, bin_details = compute_expected_calibration_error(y_true, probs, n_bins=5)
    assert 0.0 <= ece <= 1.0
    assert len(bin_details["bin_lower"]) == 5
    assert len(bin_details["bin_accuracies"]) == 5
    assert len(bin_details["bin_counts"]) == 5


def test_brier_score_and_log_loss():
    y_true = np.array([0, 1])
    probs_fake = np.array([0.0, 1.0])
    perfect_brier = compute_brier_score(y_true, probs_fake)
    assert perfect_brier == 0.0

    worst_probs = np.array([1.0, 0.0])
    worst_brier = compute_brier_score(y_true, worst_probs)
    assert worst_brier == 1.0

    log_loss = compute_log_loss(y_true, np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert log_loss < 1e-4
