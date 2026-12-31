"""Text preprocessing, label mapping, and dataset auditing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# Native ProsusAI/finbert label mapping (from Hugging Face config.json)
FINBERT_ID2LABEL: dict[int, str] = {0: "positive", 1: "negative", 2: "neutral"}
FINBERT_LABEL2ID: dict[str, int] = {"positive": 0, "negative": 1, "neutral": 2}
CANONICAL_LABELS: tuple[str, ...] = ("positive", "negative", "neutral")


@dataclass(frozen=True)
class LabelMapping:
    """Normalized bidirectional label mapping derived from a model config."""

    id2label: dict[int, str]
    label2id: dict[str, int]

    @classmethod
    def from_model_config(cls, config: Any) -> "LabelMapping":
        """Build a normalized LabelMapping from a Hugging Face model config."""
        raw_id2label = getattr(config, "id2label", None)
        if not raw_id2label:
            raise ValueError("Model config does not define id2label.")

        id2label = {int(k): str(v).strip().lower() for k, v in raw_id2label.items()}
        label2id = {v: k for k, v in id2label.items()}

        missing = [lbl for lbl in CANONICAL_LABELS if lbl not in label2id]
        if missing:
            raise ValueError(
                f"Model config is missing required sentiment labels {missing}. "
                f"Found: {sorted(label2id.keys())}"
            )
        return cls(id2label=id2label, label2id=label2id)

    @classmethod
    def finbert_default(cls) -> "LabelMapping":
        """Return the native ProsusAI/finbert label mapping."""
        return cls(id2label=dict(FINBERT_ID2LABEL), label2id=dict(FINBERT_LABEL2ID))

    @property
    def positive_id(self) -> int:
        return self.label2id["positive"]

    @property
    def negative_id(self) -> int:
        return self.label2id["negative"]

    @property
    def neutral_id(self) -> int:
        return self.label2id["neutral"]

    def encode(self, labels: list[str] | pd.Series) -> list[int]:
        """Encode string sentiment labels into integer IDs."""
        encoded: list[int] = []
        for lbl in labels:
            key = str(lbl).strip().lower()
            if key not in self.label2id:
                raise ValueError(f"Unknown sentiment label: {lbl!r}")
            encoded.append(self.label2id[key])
        return encoded

    def decode(self, ids: list[int] | np.ndarray | pd.Series) -> list[str]:
        """Decode integer label IDs into lowercase sentiment strings."""
        decoded: list[str] = []
        for idx in ids:
            key = int(idx)
            if key not in self.id2label:
                raise ValueError(f"Unknown label ID: {idx!r}")
            decoded.append(self.id2label[key])
        return decoded


def compute_sentiment_score(
    probabilities: np.ndarray,
    mapping: LabelMapping,
) -> np.ndarray:
    """Compute continuous sentiment score S = P(positive) - P(negative).

    Parameters
    ----------
    probabilities:
        Array of shape (N, C) containing class probabilities that sum to 1 along axis=-1.
    mapping:
        LabelMapping specifying which column corresponds to positive and negative.
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(f"Expected 2D probability array, got shape {probs.shape}")

    row_sums = probs.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        raise ValueError(
            f"Probabilities must sum to 1.0 per row (min={row_sums.min():.6f}, max={row_sums.max():.6f})."
        )
    if np.any(probs < -1e-6) or np.any(probs > 1.0 + 1e-6):
        raise ValueError("Probabilities must lie in [0, 1].")

    scores = probs[:, mapping.positive_id] - probs[:, mapping.negative_id]
    return np.clip(scores, -1.0, 1.0)


def clean_text_series(texts: pd.Series) -> pd.Series:
    """Normalize whitespace and coerce missing text values to empty strings."""
    return (
        texts.fillna("")
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def deduplicate_news(
    df: pd.DataFrame,
    text_col: str = "title",
    date_col: str | None = "search_date",
    link_col: str | None = "link",
) -> pd.DataFrame:
    """Deterministically clean and deduplicate a news DataFrame.

    Sorts before deduplication so the retained record does not depend on filesystem
    glob ordering. Drops rows with empty text.
    """
    cleaned = df.copy()
    if text_col not in cleaned.columns:
        raise ValueError(f"Missing required text column: {text_col!r}")

    cleaned[text_col] = clean_text_series(cleaned[text_col])
    cleaned = cleaned[cleaned[text_col].str.len() > 0].copy()

    sort_cols = [c for c in (date_col, text_col, link_col) if c and c in cleaned.columns]
    if sort_cols:
        cleaned = cleaned.sort_values(sort_cols, kind="mergesort")

    if link_col and link_col in cleaned.columns:
        has_link = cleaned[link_col].notna() & (cleaned[link_col].astype(str).str.strip() != "")
        dedup_links = cleaned[has_link].drop_duplicates(subset=[link_col], keep="first")
        no_links = cleaned[~has_link]
        cleaned = pd.concat([dedup_links, no_links], ignore_index=True)

    cleaned = cleaned.drop_duplicates(subset=[text_col], keep="first").reset_index(drop=True)
    return cleaned


def audit_labeled_dataset(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "sentiment",
) -> dict[str, Any]:
    """Audit a labeled sentiment dataset for quality issues and class imbalance."""
    n_rows = int(len(df))
    missing_text = int(df[text_col].isna().sum() + (df[text_col].fillna("").astype(str).str.strip() == "").sum())
    missing_label = int(df[label_col].isna().sum())

    normalized_text = clean_text_series(df[text_col])
    normalized_label = df[label_col].astype(str).str.strip().str.lower()

    exact_duplicate_texts = int(normalized_text.duplicated(keep=False).sum())
    n_unique_texts = int(normalized_text.nunique())
    n_duplicate_rows_to_drop = n_rows - n_unique_texts

    label_per_text = pd.DataFrame({"text": normalized_text, "label": normalized_label}).groupby("text")["label"].nunique()
    conflicting_texts = int((label_per_text > 1).sum())

    class_counts = {str(k): int(v) for k, v in normalized_label.value_counts().items()}
    class_ratios = {k: round(v / n_rows, 4) if n_rows > 0 else 0.0 for k, v in class_counts.items()}

    return {
        "n_rows": n_rows,
        "n_unique_texts": n_unique_texts,
        "n_duplicate_rows": n_duplicate_rows_to_drop,
        "n_rows_in_duplicate_groups": exact_duplicate_texts,
        "n_conflicting_label_texts": conflicting_texts,
        "missing_text": missing_text,
        "missing_label": missing_label,
        "class_counts": class_counts,
        "class_ratios": class_ratios,
    }
