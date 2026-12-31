"""Dataset loading and leak-free stratified splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from .preprocessing import LabelMapping, clean_text_series


@dataclass(frozen=True)
class DatasetSplits:
    """Container for train, validation, and test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def load_local_sentiment_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load a local sentiment CSV (either headerless `sentiment,text` or with header)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Sentiment dataset not found at {path}")

    with path.open("r", encoding="latin-1") as f:
        first_line = f.readline().strip().lower()

    if first_line.startswith("sentiment,text") or first_line.startswith("text,sentiment"):
        df = pd.read_csv(path, encoding="utf-8-sig")
    else:
        df = pd.read_csv(path, encoding="latin-1", names=["sentiment", "text"])

    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
    df["text"] = clean_text_series(df["text"])
    df = df[(df["text"].str.len() > 0) & df["sentiment"].isin(["positive", "negative", "neutral"])].copy()
    return df.reset_index(drop=True)


def load_financial_phrasebank(
    config_name: str = "sentences_50agree",
    local_csv_path: str | Path | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load Financial PhraseBank from local CSV if present, else Hugging Face Hub zip archive."""
    if local_csv_path is not None and Path(local_csv_path).exists():
        return load_local_sentiment_csv(local_csv_path), f"local:{local_csv_path}"

    import zipfile
    from huggingface_hub import hf_hub_download

    config_to_file = {
        "sentences_50agree": "FinancialPhraseBank-v1.0/Sentences_50Agree.txt",
        "sentences_66agree": "FinancialPhraseBank-v1.0/Sentences_66Agree.txt",
        "sentences_75agree": "FinancialPhraseBank-v1.0/Sentences_75Agree.txt",
        "sentences_allagree": "FinancialPhraseBank-v1.0/Sentences_AllAgree.txt",
    }
    if config_name not in config_to_file:
        raise ValueError(f"Unsupported Financial PhraseBank config: {config_name!r}")

    zip_path = hf_hub_download(
        repo_id="takala/financial_phrasebank",
        filename="data/FinancialPhraseBank-v1.0.zip",
        repo_type="dataset",
    )
    rows: list[dict[str, str]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(config_to_file[config_name]) as f:
            for raw_line in f:
                line = raw_line.decode("latin-1").strip()
                if not line or "@" not in line:
                    continue
                sentence, sentiment = line.rsplit("@", 1)
                rows.append({"text": sentence.strip(), "sentiment": sentiment.strip().lower()})

    df = pd.DataFrame(rows)
    df["text"] = clean_text_series(df["text"])
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df, f"huggingface:takala/financial_phrasebank/{config_name}"


def create_stratified_splits(
    df: pd.DataFrame,
    mapping: LabelMapping | None = None,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    deduplicate: bool = True,
) -> tuple[DatasetSplits, dict[str, Any]]:
    """Create leak-free stratified train/validation/test splits.

    Deduplicates exact text duplicates *before* splitting so identical sentences
    cannot appear across train and evaluation splits.
    """
    if not abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    label_mapping = mapping or LabelMapping.finbert_default()
    work = df.copy()
    work["text"] = clean_text_series(work["text"])
    work["sentiment"] = work["sentiment"].astype(str).str.strip().str.lower()
    work = work[work["text"].str.len() > 0].copy()

    n_before = len(work)
    if deduplicate:
        work = work.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    n_after = len(work)

    work["label"] = label_mapping.encode(work["sentiment"])

    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        work,
        test_size=temp_ratio,
        random_state=seed,
        stratify=work["label"],
    )

    test_share_of_temp = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_share_of_temp,
        random_state=seed,
        stratify=temp_df["label"],
    )

    splits = DatasetSplits(
        train=train_df.reset_index(drop=True),
        val=val_df.reset_index(drop=True),
        test=test_df.reset_index(drop=True),
    )

    # Verify zero text overlap across splits
    train_texts = set(splits.train["text"])
    val_texts = set(splits.val["text"])
    test_texts = set(splits.test["text"])
    overlap = {
        "train_val": len(train_texts & val_texts),
        "train_test": len(train_texts & test_texts),
        "val_test": len(val_texts & test_texts),
    }

    metadata = {
        "n_before_dedup": n_before,
        "n_after_dedup": n_after,
        "n_duplicates_removed": n_before - n_after,
        "n_train": len(splits.train),
        "n_val": len(splits.val),
        "n_test": len(splits.test),
        "split_text_overlap": overlap,
        "seed": seed,
    }
    return splits, metadata


AGREEMENT_GROUPS = ("AllAgree", "75Agree", "66Agree", "50Agree")


def phrasebank_groups(test: pd.DataFrame, source: str) -> list[str] | None:
    """Assign each (sentence, label) to its strictest matching PhraseBank subset."""
    if not source.startswith("huggingface:takala/financial_phrasebank/"):
        return None

    groups = {}
    for group in AGREEMENT_GROUPS:
        subset, _ = load_financial_phrasebank("sentences_" + group.lower())
        for key in zip(subset["text"], subset["sentiment"]):
            groups.setdefault(key, group)

    try:
        return [groups[key] for key in zip(test["text"], test["sentiment"])]
    except KeyError as exc:
        raise ValueError("Test sentence and label missing from PhraseBank") from exc
