"""
Unit tests for Shortcut Robustness and Prediction Sensitivity evaluation.
"""

import numpy as np
import pytest

from fraudspotter.evaluation.shortcut_robustness import (
    ShortcutRobustnessEvaluator,
    compute_prediction_sensitivity,
)


def test_compute_prediction_sensitivity():
    y_base = np.array([1, 1, 0, 0, 1])
    y_pert = np.array([1, 0, 0, 1, 1])  # 2 flips: idx 1 (1->0), idx 3 (0->1)

    sens = compute_prediction_sensitivity(y_base, y_pert)

    assert sens["total_flips"] == 2
    assert sens["agreement_pct"] == pytest.approx(60.0)
    assert sens["flip_pct"] == pytest.approx(40.0)
    assert sens["fake_to_real_flips"] == 1
    assert sens["real_to_fake_flips"] == 1
    assert sens["fake_to_real_pct"] == pytest.approx(20.0)
    assert sens["real_to_fake_pct"] == pytest.approx(20.0)


def test_sensitivity_with_probabilities():
    y_base = np.array([1, 0])
    y_pert = np.array([1, 0])
    p_base = np.array([0.9, 0.1])
    p_pert = np.array([0.7, 0.2])  # deltas: 0.2, 0.1

    sens = compute_prediction_sensitivity(y_base, y_pert, y_prob_base=p_base, y_prob_pert=p_pert)

    assert sens["agreement_pct"] == pytest.approx(100.0)
    assert sens["total_flips"] == 0
    assert sens["mean_abs_prob_change"] == pytest.approx(0.15)


def test_shortcut_robustness_evaluator_triplet():
    y_true = np.array([1, 1, 0, 0])
    p_r1 = np.array([1, 1, 0, 0])
    p_r2 = np.array([1, 0, 0, 0])  # 1 flip
    p_r3 = np.array([0, 0, 0, 0])  # 2 flips

    evaluator = ShortcutRobustnessEvaluator(y_true)
    results = evaluator.evaluate_triplet(
        preds_r1=p_r1,
        probs_r1=None,
        preds_r2=p_r2,
        probs_r2=None,
        preds_r3=p_r3,
        probs_r3=None,
    )

    assert "R1_original" in results
    assert "R2_conservative_masked" in results
    assert "R3_aggressive_masked" in results
    assert "sensitivity_R1_to_R2" in results
    assert "sensitivity_R1_to_R3" in results

    assert results["R1_original"]["accuracy"] == pytest.approx(1.0)
    assert results["R2_conservative_masked"]["accuracy"] == pytest.approx(0.75)
    assert results["sensitivity_R1_to_R2"]["total_flips"] == 1
