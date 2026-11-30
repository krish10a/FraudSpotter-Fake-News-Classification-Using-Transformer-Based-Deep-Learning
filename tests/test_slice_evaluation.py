"""
Unit tests for Slice Evaluation module.
"""

import numpy as np
import pandas as pd
import pytest

from fraudspotter.evaluation.slice_evaluation import SliceEvaluator, evaluate_single_slice


def test_evaluate_single_slice_imbalance_warning():
    # 100 samples, only 2 FAKE (severe imbalance)
    y_true = np.array([0] * 98 + [1] * 2)
    y_pred = np.array([0] * 98 + [1] * 2)

    metrics = evaluate_single_slice(
        slice_name="test_imbalanced",
        y_true_slice=y_true,
        y_pred_slice=y_pred,
        y_prob_slice=None,
        total_dataset_size=1000,
    )

    assert metrics["num_records"] == 100
    assert metrics["pct_of_dataset"] == pytest.approx(10.0)
    assert metrics["is_imbalanced_slice"] is True
    assert metrics["warning_flag"] is not None
    assert metrics["accuracy"] == 1.0


def test_slice_evaluator_dataframe():
    df = pd.DataFrame(
        {
            "record_id": [1, 2, 3, 4],
            "title": ["A", "B", "C", "D"],
            "body": [
                "WASHINGTON (Reuters) - Fact 1",
                "Featured Image via Getty Images. Text",
                "Normal story",
                "According to Reuters normal article",
            ],
            "label": [1, 0, 0, 1],
        }
    )

    y_pred = np.array([1, 0, 0, 1])

    results = SliceEvaluator.evaluate_slices(df, y_pred)

    assert "slice_A_with_artifacts" in results
    assert "slice_A_without_artifacts" in results
    assert "slice_B_with_publisher_attribution" in results
    assert "slice_C_with_image_cms_metadata" in results

    # All predictions matched ground truth
    for s_res in results.values():
        if s_res["num_records"] > 0:
            assert s_res["accuracy"] == 1.0
