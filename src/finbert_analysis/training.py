"""FinBERT fine-tuning pipeline preserving native model label mapping."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from .config import set_seed
from .data import DatasetSplits
from .evaluation import compute_classification_metrics
from .preprocessing import LabelMapping


def fine_tune_finbert(
    splits: DatasetSplits,
    model_name: str = "ProsusAI/finbert",
    output_dir: str | Path = "models/finbert_sentiment",
    max_length: int = 128,
    num_train_epochs: int = 3,
    train_batch_size: int = 16,
    eval_batch_size: int = 32,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    early_stopping_patience: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune FinBERT using its native label mapping and dynamic padding.

    Returns test metrics, training/validation log history, and test predictions.
    """
    set_seed(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    mapping = LabelMapping.from_model_config(model.config)

    # Re-encode labels using the model's native label2id to avoid scrambling the classifier head
    def _to_hf_dataset(df):
        encoded_labels = mapping.encode(df["sentiment"])
        return Dataset.from_dict({"text": df["text"].tolist(), "label": encoded_labels})

    ds = DatasetDict(
        {
            "train": _to_hf_dataset(splits.train),
            "validation": _to_hf_dataset(splits.val),
            "test": _to_hf_dataset(splits.test),
        }
    )

    def _tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    tokenized = ds.map(_tokenize, batched=True, remove_columns=["text"])
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def _compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        m = compute_classification_metrics(labels, preds, mapping=mapping)
        return {
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
        }

    steps_per_epoch = max(1, (len(tokenized["train"]) + train_batch_size - 1) // train_batch_size)
    warmup_steps = int(steps_per_epoch * num_train_epochs * warmup_ratio)

    training_args = TrainingArguments(
        output_dir=str(out_path / "checkpoints"),
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        seed=seed,
        data_seed=seed,
        report_to=[],
    )

    callbacks = []
    if early_stopping_patience > 0 and num_train_epochs > 1:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=early_stopping_patience))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=_compute_metrics,
        callbacks=callbacks,
    )

    trainer.train()

    # Save best model and tokenizer
    model.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)

    # Final evaluation on held-out test set
    test_output = trainer.predict(tokenized["test"])
    test_logits = test_output.predictions
    test_probs = torch.softmax(torch.tensor(test_logits), dim=-1).numpy()
    test_preds = np.argmax(test_probs, axis=-1)
    test_labels = np.asarray(tokenized["test"]["label"], dtype=int)
    test_metrics = compute_classification_metrics(test_labels, test_preds, mapping=mapping)

    return {
        "mapping": mapping,
        "test_metrics": test_metrics,
        "test_predictions": test_preds,
        "test_probabilities": test_probs,
        "test_labels": test_labels,
        "log_history": trainer.state.log_history,
        "output_dir": str(out_path),
    }
