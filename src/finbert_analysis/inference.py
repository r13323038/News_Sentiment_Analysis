"""Single-pass batch sentiment inference with FinBERT-compatible models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import get_device
from .preprocessing import LabelMapping, clean_text_series, compute_sentiment_score


class SentimentPredictor:
    """Wrapper for deterministic single-pass batch sentiment inference."""

    def __init__(
        self,
        model_name_or_path: str | Path,
        max_length: int = 128,
        device: str | None = None,
    ) -> None:
        self.model_name_or_path = str(model_name_or_path)
        self.max_length = max_length
        self.device = get_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name_or_path)
        self.model.to(self.device)
        self.model.eval()
        self.mapping = LabelMapping.from_model_config(self.model.config)

    def predict_batch(
        self,
        texts: list[str] | pd.Series,
        batch_size: int = 32,
    ) -> pd.DataFrame:
        """Run single-pass inference returning labels, probabilities, confidence, and scores."""
        cleaned = clean_text_series(pd.Series(texts)).tolist()
        if not cleaned:
            return pd.DataFrame(
                columns=[
                    "predicted_id",
                    "predicted_label",
                    "confidence",
                    "sentiment_score",
                    "prob_positive",
                    "prob_negative",
                    "prob_neutral",
                ]
            )

        all_probs: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(cleaned), batch_size):
                batch_texts = cleaned[start : start + batch_size]
                encoded = self.tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                logits = self.model(**encoded).logits
                probs = F.softmax(logits, dim=-1).cpu().numpy()
                all_probs.append(probs)

        probs_arr = np.vstack(all_probs)
        pred_ids = np.argmax(probs_arr, axis=1)
        pred_labels = self.mapping.decode(pred_ids)
        confidences = np.max(probs_arr, axis=1)
        scores = compute_sentiment_score(probs_arr, self.mapping)

        result = pd.DataFrame(
            {
                "predicted_id": pred_ids.astype(int),
                "predicted_label": pred_labels,
                "confidence": confidences.astype(float),
                "sentiment_score": scores.astype(float),
                "prob_positive": probs_arr[:, self.mapping.positive_id].astype(float),
                "prob_negative": probs_arr[:, self.mapping.negative_id].astype(float),
                "prob_neutral": probs_arr[:, self.mapping.neutral_id].astype(float),
            }
        )
        validate_inference_output(result)
        return result


def validate_inference_output(df: pd.DataFrame) -> None:
    """Validate inference output schema, probability simplex, and score bounds."""
    required_cols = {
        "predicted_id",
        "predicted_label",
        "confidence",
        "sentiment_score",
        "prob_positive",
        "prob_negative",
        "prob_neutral",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Inference output missing columns: {sorted(missing)}")

    if df.empty:
        return

    if df[list(required_cols)].isna().any().any():
        raise ValueError("Inference output contains NaN values.")

    prob_sum = df["prob_positive"] + df["prob_negative"] + df["prob_neutral"]
    if not np.allclose(prob_sum.to_numpy(), 1.0, atol=1e-4):
        raise ValueError("Predicted class probabilities do not sum to 1.0.")

    if (df["sentiment_score"] < -1.0 - 1e-6).any() or (df["sentiment_score"] > 1.0 + 1e-6).any():
        raise ValueError("Sentiment scores fall outside [-1, 1].")
