"""PhraseBank subset membership and paired classification results."""

import numpy as np
import pandas as pd
import pytest

from finbert_analysis import data
from finbert_analysis.evaluation import build_error_analysis, paired_outcomes


def test_strictest_subset_matches_both_text_and_label(monkeypatch):
    test = pd.DataFrame({
        "text": ["same", "b", "c", "same"],
        "sentiment": ["positive", "neutral", "negative", "neutral"],
    })
    sizes = {"allagree": 1, "75agree": 2, "66agree": 3, "50agree": 4}

    def load(name):
        return test.iloc[:sizes[name.removeprefix("sentences_")]], name

    monkeypatch.setattr(data, "load_financial_phrasebank", load)
    source = "huggingface:takala/financial_phrasebank/sentences_50agree"
    assert data.phrasebank_groups(test, source) == ["AllAgree", "75Agree", "66Agree", "50Agree"]
    with pytest.raises(ValueError, match="missing"):
        data.phrasebank_groups(test.assign(text="absent"), source)


def test_local_csv_has_no_assumed_agreement():
    assert data.phrasebank_groups(pd.DataFrame(), "local:all_data.csv") is None


@pytest.mark.parametrize("mistake", [False, True])
def test_group_counts_include_correct_predictions(mistake):
    pred = [0, 1, 0 if mistake else 2]
    report = build_error_analysis(
        ["a", "b", "c"], [0, 1, 2], pred, np.eye(3)[pred],
        agreement_tiers=["AllAgree", "50Agree", "50Agree"],
    )
    assert report["by_agreement_tier"] == {
        "AllAgree": {"n_samples": 1, "n_errors": 0, "accuracy": 1.0},
        "50Agree": {"n_samples": 2, "n_errors": int(mistake), "accuracy": 0.5 if mistake else 1.0},
    }
    if mistake:
        assert report["high_confidence_errors"][0]["agreement_tier"] == "50Agree"


@pytest.mark.parametrize("groups", [[], ["unknown"]])
def test_invalid_groups_rejected(groups):
    with pytest.raises(ValueError):
        build_error_analysis(["a"], [0], [0], np.eye(3)[:1], agreement_tiers=groups)


def test_paired_changes():
    assert paired_outcomes([0, 1, 2, 0, 1], [0, 0, 2, 1, 0], [0, 1, 1, 2, 1]) == {
        "both_correct": 1, "corrected": 2, "new_errors": 1, "both_wrong": 1,
    }
    with pytest.raises(ValueError):
        paired_outcomes([0], [], [0])
