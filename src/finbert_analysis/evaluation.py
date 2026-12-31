"""Model evaluation, baseline models, and structured error analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline

from .data import AGREEMENT_GROUPS
from .preprocessing import CANONICAL_LABELS, LabelMapping


def compute_classification_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    mapping: LabelMapping | None = None,
) -> dict[str, Any]:
    """Compute comprehensive multi-class classification metrics."""
    label_mapping = mapping or LabelMapping.finbert_default()
    label_order = [label_mapping.label2id[name] for name in CANONICAL_LABELS]
    target_names = list(CANONICAL_LABELS)

    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=label_order, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=label_order, average="weighted", zero_division=0))

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=label_order,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": round(float(report[name]["precision"]), 4),
            "recall": round(float(report[name]["recall"]), 4),
            "f1": round(float(report[name]["f1-score"]), 4),
            "support": int(report[name]["support"]),
        }
        for name in target_names
    }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=label_order)

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": target_names,
            "matrix": cm.tolist(),
        },
        "n_samples": int(len(y_true_arr)),
    }


def run_majority_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    mapping: LabelMapping | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Fit a majority-class baseline on train_df and evaluate on test_df."""
    clf = DummyClassifier(strategy="most_frequent")
    clf.fit(train_df["text"], train_df["label"])
    preds = clf.predict(test_df["text"])
    metrics = compute_classification_metrics(test_df["label"].to_numpy(), preds, mapping=mapping)
    return metrics, preds


def run_tfidf_logreg_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    mapping: LabelMapping | None = None,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    """Train TF-IDF + Logistic Regression baseline, tuning C on validation macro F1."""
    best_c = 1.0
    best_val_f1 = -1.0
    best_pipeline: Pipeline | None = None

    for c_val in (0.25, 1.0, 2.0, 4.0):
        pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=15000,
                        min_df=2,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=c_val,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipe.fit(train_df["text"], train_df["label"])
        val_preds = pipe.predict(val_df["text"])
        val_f1 = float(f1_score(val_df["label"], val_preds, average="macro", zero_division=0))
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_c = c_val
            best_pipeline = pipe

    assert best_pipeline is not None
    test_preds = best_pipeline.predict(test_df["text"])
    test_probs = best_pipeline.predict_proba(test_df["text"])

    test_metrics = compute_classification_metrics(test_df["label"].to_numpy(), test_preds, mapping=mapping)
    meta = {
        "best_C": best_c,
        "val_macro_f1": round(best_val_f1, 4),
    }
    return test_metrics, meta, test_preds, test_probs


def build_error_analysis(
    texts: list[str] | pd.Series,
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    probabilities: np.ndarray,
    mapping: LabelMapping | None = None,
    top_k: int = 15,
    agreement_tiers: list[str] | pd.Series | None = None,
) -> dict[str, Any]:
    """Summarize misclassifications, confusion pairs, agreement tiers, and top-confidence errors."""
    label_mapping = mapping or LabelMapping.finbert_default()
    true_labels = label_mapping.decode(y_true)
    pred_labels = label_mapping.decode(y_pred)
    probs = np.asarray(probabilities, dtype=np.float64)
    confidences = probs.max(axis=1)
    tier_list = list(agreement_tiers) if agreement_tiers is not None else [None] * len(true_labels)

    if len({len(texts), len(true_labels), len(pred_labels), len(probs), len(tier_list)}) != 1:
        raise ValueError("Expected one prediction, probability vector and group per sentence")
    if agreement_tiers is not None and set(tier_list).difference(AGREEMENT_GROUPS):
        raise ValueError("Unknown PhraseBank agreement group")

    tier_summary: dict[str, dict[str, Any]] = {}
    if agreement_tiers is not None:
        tier_df = pd.DataFrame(
            {
                "tier": tier_list,
                "correct": [t == p for t, p in zip(true_labels, pred_labels)],
            }
        )
        for tier_name in AGREEMENT_GROUPS:
            sub = tier_df[tier_df["tier"] == tier_name]
            n_tier = int(len(sub))
            if n_tier > 0:
                n_err = int((~sub["correct"]).sum())
                tier_summary[tier_name] = {
                    "n_samples": n_tier,
                    "n_errors": n_err,
                    "accuracy": round(float(sub["correct"].mean()), 4),
                }

    records = []
    for idx, (text, t_lbl, p_lbl, conf, tier_val) in enumerate(
        zip(texts, true_labels, pred_labels, confidences, tier_list)
    ):
        if t_lbl != p_lbl:
            rec: dict[str, Any] = {
                "index": idx,
                "text": str(text),
                "true_label": t_lbl,
                "predicted_label": p_lbl,
                "confidence": round(float(conf), 4),
                "confusion_pair": f"{t_lbl} -> {p_lbl}",
            }
            if tier_val is not None:
                rec["agreement_tier"] = str(tier_val)
            records.append(rec)

    err_df = pd.DataFrame(records)
    if err_df.empty:
        out: dict[str, Any] = {
            "n_errors": 0,
            "error_rate": 0.0,
            "confusion_pairs": {},
            "high_confidence_errors": [],
        }
        if tier_summary:
            out["by_agreement_tier"] = tier_summary
        return out

    pair_counts = {str(k): int(v) for k, v in err_df["confusion_pair"].value_counts().items()}
    high_conf = err_df.sort_values("confidence", ascending=False).head(top_k).to_dict(orient="records")

    result: dict[str, Any] = {
        "n_errors": int(len(err_df)),
        "error_rate": round(float(len(err_df) / len(true_labels)), 4),
        "confusion_pairs": pair_counts,
    }
    if tier_summary:
        result["by_agreement_tier"] = tier_summary
    result["high_confidence_errors"] = high_conf
    return result


def paired_outcomes(y_true, original, tuned) -> dict[str, int]:
    """Count paired outcomes for predictions in the same test order and label space."""
    truth = np.asarray(y_true)
    if truth.ndim != 1 or truth.shape != np.shape(original) or truth.shape != np.shape(tuned):
        raise ValueError("Expected aligned one-dimensional prediction and label arrays")
    before = truth == np.asarray(original)
    after = truth == np.asarray(tuned)
    return {
        "both_correct": int((before & after).sum()),
        "corrected": int((~before & after).sum()),
        "new_errors": int((before & ~after).sum()),
        "both_wrong": int((~before & ~after).sum()),
    }
