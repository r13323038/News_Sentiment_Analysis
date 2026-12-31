"""Tests for sentiment score bounds and inference output validation."""

import numpy as np
import pandas as pd
import pytest

from finbert_analysis.inference import validate_inference_output
from finbert_analysis.preprocessing import LabelMapping, compute_sentiment_score


def test_sentiment_score_bounds_and_validation():
    mapping = LabelMapping.finbert_default()
    probs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    scores = compute_sentiment_score(probs, mapping)
    assert np.allclose(scores, [1.0, -1.0, 0.0])

    with pytest.raises(ValueError, match="sum to 1.0"):
        compute_sentiment_score(np.array([[0.5, 0.5, 0.5]]), mapping)


def test_validate_inference_output_catches_invalid_rows():
    valid = pd.DataFrame(
        {
            "predicted_id": [0, 2],
            "predicted_label": ["positive", "neutral"],
            "confidence": [0.8, 0.6],
            "sentiment_score": [0.7, 0.0],
            "prob_positive": [0.8, 0.2],
            "prob_negative": [0.1, 0.2],
            "prob_neutral": [0.1, 0.6],
        }
    )
    validate_inference_output(valid)

    bad_sum = valid.copy()
    bad_sum.loc[0, "prob_positive"] = 0.99
    with pytest.raises(ValueError, match="do not sum to 1.0"):
        validate_inference_output(bad_sum)

    bad_score = valid.copy()
    bad_score.loc[0, "sentiment_score"] = 1.5
    with pytest.raises(ValueError, match="outside"):
        validate_inference_output(bad_score)
