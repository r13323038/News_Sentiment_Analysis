"""Tests for label mapping consistency and model config compatibility."""

from types import SimpleNamespace

import numpy as np
import pytest

from finbert_analysis.preprocessing import LabelMapping, compute_sentiment_score


def test_finbert_default_mapping():
    mapping = LabelMapping.finbert_default()
    assert mapping.id2label == {0: "positive", 1: "negative", 2: "neutral"}
    assert mapping.label2id == {"positive": 0, "negative": 1, "neutral": 2}
    assert mapping.encode(["positive", "negative", "neutral"]) == [0, 1, 2]
    assert mapping.decode([0, 1, 2]) == ["positive", "negative", "neutral"]


def test_from_model_config_handles_custom_order():
    custom_cfg = SimpleNamespace(id2label={0: "NEGATIVE", 1: "Neutral", 2: "Positive"})
    mapping = LabelMapping.from_model_config(custom_cfg)
    assert mapping.negative_id == 0
    assert mapping.neutral_id == 1
    assert mapping.positive_id == 2
    assert mapping.encode(["positive", "negative", "neutral"]) == [2, 0, 1]
    assert mapping.decode([2, 0, 1]) == ["positive", "negative", "neutral"]


def test_sentiment_score_invariant_to_label_order():
    # Same underlying probabilities: P(pos)=0.7, P(neg)=0.1, P(neu)=0.2 -> S = +0.6
    finbert_map = LabelMapping.finbert_default()  # [pos, neg, neu]
    custom_map = LabelMapping.from_model_config(
        SimpleNamespace(id2label={0: "negative", 1: "neutral", 2: "positive"})
    )

    probs_finbert = np.array([[0.7, 0.1, 0.2]])
    probs_custom = np.array([[0.1, 0.2, 0.7]])

    s1 = compute_sentiment_score(probs_finbert, finbert_map)
    s2 = compute_sentiment_score(probs_custom, custom_map)
    assert np.allclose(s1, [0.6])
    assert np.allclose(s2, [0.6])


def test_invalid_model_config_raises():
    bad_cfg = SimpleNamespace(id2label={0: "bullish", 1: "bearish"})
    with pytest.raises(ValueError, match="missing required sentiment labels"):
        LabelMapping.from_model_config(bad_cfg)
