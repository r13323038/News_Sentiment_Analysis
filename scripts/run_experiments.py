"""Run the full sentiment classification benchmark and error analysis pipeline.

Models evaluated on the identical leak-free stratified test split:
1. Majority Class Baseline
2. TF-IDF + Logistic Regression (C tuned on validation macro F1)
3. Original ProsusAI/finbert (pretrained, native label mapping)
4. Fine-tuned ProsusAI/finbert (native label mapping, dynamic padding, val selection)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from finbert_analysis.config import get_device, get_project_root, load_config, set_seed
from finbert_analysis.data import create_stratified_splits, load_financial_phrasebank
from finbert_analysis.evaluation import (
    build_error_analysis,
    compute_classification_metrics,
    run_majority_baseline,
    run_tfidf_logreg_baseline,
)
from finbert_analysis.inference import SentimentPredictor
from finbert_analysis.preprocessing import LabelMapping, audit_labeled_dataset
from finbert_analysis.training import fine_tune_finbert

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinBERT benchmark experiments.")
    parser.add_argument("--config", type=str, default=None, help="Path to experiment YAML config.")
    parser.add_argument("--skip-finetune", action="store_true", help="Skip FinBERT fine-tuning.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    args = parser.parse_args()

    root = get_project_root()
    cfg = load_config(args.config)
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)

    metrics_dir = root / cfg["outputs"]["metrics_dir"]
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset and run audit
    local_csv = root / cfg["data"]["local_csv_path"]
    df, data_source = load_financial_phrasebank(
        config_name=cfg["data"]["hf_dataset_config"],
        local_csv_path=local_csv,
    )
    logger.info("Loaded %d rows from %s", len(df), data_source)

    audit = audit_labeled_dataset(df)
    audit["data_source"] = data_source

    mapping = LabelMapping.finbert_default()
    splits, split_meta = create_stratified_splits(
        df,
        mapping=mapping,
        train_ratio=float(cfg["data"]["train_ratio"]),
        val_ratio=float(cfg["data"]["val_ratio"]),
        test_ratio=float(cfg["data"]["test_ratio"]),
        seed=seed,
        deduplicate=bool(cfg["data"]["deduplicate_before_split"]),
    )
    audit["split_metadata"] = split_meta
    (metrics_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    logger.info("Dataset audit saved. Split sizes: train=%d, val=%d, test=%d",
                len(splits.train), len(splits.val), len(splits.test))

    results: dict[str, Any] = {
        "data_source": data_source,
        "seed": seed,
        "device": str(get_device()),
        "split_metadata": split_meta,
        "models": {},
    }

    # 2. Majority Baseline
    logger.info("Evaluating Majority Class Baseline...")
    maj_metrics, _ = run_majority_baseline(splits.train, splits.test, mapping=mapping)
    results["models"]["Majority Baseline"] = maj_metrics

    # 3. TF-IDF + Logistic Regression
    logger.info("Evaluating TF-IDF + Logistic Regression Baseline...")
    tfidf_metrics, tfidf_meta, _, _ = run_tfidf_logreg_baseline(
        splits.train, splits.val, splits.test, mapping=mapping, seed=seed
    )
    tfidf_metrics["hyperparameters"] = tfidf_meta
    results["models"]["TF-IDF + Logistic Regression"] = tfidf_metrics

    # 4. Original ProsusAI/finbert
    pretrained_name = cfg["model"]["pretrained_name"]
    max_length = int(cfg["model"]["max_length"])
    batch_size = int(cfg["inference"]["batch_size"])

    logger.info("Evaluating Original %s...", pretrained_name)
    orig_predictor = SentimentPredictor(pretrained_name, max_length=max_length)
    orig_pred_df = orig_predictor.predict_batch(splits.test["text"], batch_size=batch_size)
    orig_probs = orig_pred_df[["prob_positive", "prob_negative", "prob_neutral"]].to_numpy()
    orig_metrics = compute_classification_metrics(
        splits.test["label"].to_numpy(),
        orig_pred_df["predicted_id"].to_numpy(),
        mapping=orig_predictor.mapping,
    )
    results["models"]["Original FinBERT"] = orig_metrics

    # Map test sentences to official Financial PhraseBank annotator-agreement tiers when available
    test_tiers: list[str] | None = None
    if data_source.startswith("huggingface:takala/financial_phrasebank"):
        df100, _ = load_financial_phrasebank("sentences_allagree")
        df75, _ = load_financial_phrasebank("sentences_75agree")
        df66, _ = load_financial_phrasebank("sentences_66agree")
        s100, s75, s66 = set(df100["text"]), set(df75["text"]), set(df66["text"])
        test_tiers = [
            "100%" if t in s100 else "75-99%" if t in s75 else "66-74%" if t in s66 else "50-65%"
            for t in splits.test["text"]
        ]

    error_analyses: dict[str, Any] = {
        "Original FinBERT": build_error_analysis(
            texts=splits.test["text"],
            y_true=splits.test["label"].to_numpy(),
            y_pred=orig_pred_df["predicted_id"].to_numpy(),
            probabilities=orig_probs,
            mapping=orig_predictor.mapping,
            agreement_tiers=test_tiers,
            top_k=15,
        )
    }

    # 5. Fine-tuned FinBERT
    if not args.skip_finetune:
        train_cfg = cfg["training"]
        epochs = args.epochs if args.epochs is not None else int(train_cfg["num_train_epochs"])
        logger.info("Fine-tuning %s for %d epochs...", pretrained_name, epochs)
        ft_out = fine_tune_finbert(
            splits=splits,
            model_name=pretrained_name,
            output_dir=root / train_cfg["output_dir"],
            max_length=max_length,
            num_train_epochs=epochs,
            train_batch_size=int(train_cfg["per_device_train_batch_size"]),
            eval_batch_size=int(train_cfg["per_device_eval_batch_size"]),
            learning_rate=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg["weight_decay"]),
            warmup_ratio=float(train_cfg["warmup_ratio"]),
            early_stopping_patience=int(train_cfg["early_stopping_patience"]),
            seed=seed,
        )
        results["models"]["Fine-tuned FinBERT"] = ft_out["test_metrics"]
        error_analyses["Fine-tuned FinBERT"] = build_error_analysis(
            texts=splits.test["text"],
            y_true=ft_out["test_labels"],
            y_pred=ft_out["test_predictions"],
            probabilities=ft_out["test_probabilities"],
            mapping=ft_out["mapping"],
            agreement_tiers=test_tiers,
            top_k=15,
        )
        (metrics_dir / "training_history.json").write_text(
            json.dumps(ft_out["log_history"], indent=2), encoding="utf-8"
        )

    # Save structured JSON and summary CSV
    (metrics_dir / "model_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (metrics_dir / "error_analysis.json").write_text(json.dumps(error_analyses, indent=2), encoding="utf-8")

    summary_rows = []
    for model_label, m in results["models"].items():
        summary_rows.append(
            {
                "Model": model_label,
                "Accuracy": m["accuracy"],
                "Macro F1": m["macro_f1"],
                "Weighted F1": m["weighted_f1"],
                "Positive F1": m["per_class"]["positive"]["f1"],
                "Negative F1": m["per_class"]["negative"]["f1"],
                "Neutral F1": m["per_class"]["neutral"]["f1"],
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(metrics_dir / "model_comparison.csv", index=False)
    logger.info("Summary:\n%s", summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
