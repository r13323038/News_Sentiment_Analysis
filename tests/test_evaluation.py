"""Tests for evaluation metrics and error analysis."""

import numpy as np

from finbert_analysis.evaluation import build_error_analysis, compute_classification_metrics
from finbert_analysis.preprocessing import LabelMapping


def test_compute_classification_metrics_and_error_analysis():
    mapping = LabelMapping.finbert_default()  # 0: positive, 1: negative, 2: neutral
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 2, 1, 2])  # one error: positive -> neutral
    probs = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.05, 0.9, 0.05],
            [0.1, 0.1, 0.8],
            [0.2, 0.1, 0.7],  # wrong with 0.7 confidence
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ]
    )
    metrics = compute_classification_metrics(y_true, y_pred, mapping=mapping)
    assert metrics["n_samples"] == 6
    assert abs(metrics["accuracy"] - 5 / 6) < 1e-3
    assert metrics["macro_f1"] > 0.8
    assert metrics["confusion_matrix"]["labels"] == ["positive", "negative", "neutral"]

    errors = build_error_analysis(
        texts=[f"Sentence {i}" for i in range(6)],
        y_true=y_true,
        y_pred=y_pred,
        probabilities=probs,
        mapping=mapping,
    )
    assert errors["n_errors"] == 1
    assert errors["confusion_pairs"] == {"positive -> neutral": 1}
    assert errors["high_confidence_errors"][0]["confidence"] == 0.7
