"""Run single-pass batch FinBERT sentiment inference on a news CSV."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from finbert_analysis.inference import SentimentPredictor
from finbert_analysis.preprocessing import deduplicate_news

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinBERT sentiment inference on news headlines.")
    parser.add_argument("--input", type=str, required=True, help="Path to input CSV with a text/title column.")
    parser.add_argument("--output", type=str, required=True, help="Path to save scored CSV.")
    parser.add_argument("--model", type=str, default="ProsusAI/finbert", help="Model name or local path.")
    parser.add_argument("--text-col", type=str, default="title", help="Name of text column.")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size.")
    parser.add_argument("--max-length", type=int, default=128, help="Tokenizer max sequence length.")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df = deduplicate_news(df, text_col=args.text_col)
    logger.info("Loaded %d deduplicated rows from %s", len(df), args.input)

    predictor = SentimentPredictor(args.model, max_length=args.max_length)
    preds = predictor.predict_batch(df[args.text_col], batch_size=args.batch_size)
    out_df = pd.concat([df.reset_index(drop=True), preds], axis=1)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info("Saved %d scored rows to %s", len(out_df), out_path)


if __name__ == "__main__":
    main()
