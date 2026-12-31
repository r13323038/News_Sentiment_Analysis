"""Tests for text preprocessing, deduplication, and leak-free splitting."""

import pandas as pd

from finbert_analysis.data import create_stratified_splits
from finbert_analysis.preprocessing import audit_labeled_dataset, deduplicate_news


def test_deduplicate_news_is_deterministic_and_drops_empty():
    df1 = pd.DataFrame(
        {
            "search_date": ["2025-11-15", "2025-11-14", "2025-11-14", "2025-11-16"],
            "title": ["Fed holds rates", "Fed holds rates", "   ", "Tech stocks rally"],
            "link": ["https://a.com/2", "https://a.com/1", "https://a.com/3", "https://a.com/4"],
        }
    )
    df2 = df1.iloc[::-1].reset_index(drop=True)

    out1 = deduplicate_news(df1)
    out2 = deduplicate_news(df2)

    assert len(out1) == 2
    assert out1["title"].tolist() == out2["title"].tolist()
    assert out1["search_date"].tolist() == out2["search_date"].tolist()


def test_audit_and_leak_free_stratified_split():
    rows = []
    for i in range(30):
        rows.append({"text": f"Positive headline {i}", "sentiment": "positive"})
    for i in range(30):
        rows.append({"text": f"Negative headline {i}", "sentiment": "negative"})
    for i in range(40):
        rows.append({"text": f"Neutral headline {i}", "sentiment": "neutral"})
    # Inject exact duplicates
    rows.append({"text": "Positive headline 0", "sentiment": "positive"})
    rows.append({"text": "Neutral headline 0", "sentiment": "neutral"})

    df = pd.DataFrame(rows)
    audit = audit_labeled_dataset(df)
    assert audit["n_rows"] == 102
    assert audit["n_unique_texts"] == 100
    assert audit["n_duplicate_rows"] == 2
    assert audit["n_conflicting_label_texts"] == 0

    splits, meta = create_stratified_splits(df, seed=42, deduplicate=True)
    assert meta["n_duplicates_removed"] == 2
    assert meta["split_text_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert len(splits.train) + len(splits.val) + len(splits.test) == 100
