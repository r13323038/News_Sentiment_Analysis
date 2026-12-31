# Financial sentiment classification with FinBERT

English · [繁體中文](README.zh-TW.md)

This experiment compares four methods for classifying English financial sentences as positive, negative, or neutral. How does further fine-tuning on Financial PhraseBank change FinBERT’s performance for each class?

## Classification results

All four methods used the same 484 test sentences. After fine-tuning, FinBERT classified 439 sentences correctly, up from 432. Macro F1 rose from 0.8867 to 0.8997.

| Model | Accuracy | Macro F1 | Positive F1 | Negative F1 | Neutral F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.5930 | 0.2482 | 0.0000 | 0.0000 | 0.7445 |
| TF-IDF + Logistic Regression | 0.7603 | 0.7096 | 0.6716 | 0.6281 | 0.8290 |
| ProsusAI/finbert | 0.8926 | 0.8867 | 0.8601 | 0.8889 | 0.9111 |
| Fine-tuned FinBERT | 0.9070 | 0.8997 | 0.8561 | 0.9120 | 0.9310 |

According to the [ProsusAI model card](https://huggingface.co/ProsusAI/finbert), the released model had already been fine-tuned on Financial PhraseBank. This comparison measures performance within that dataset. The experiment did not include an independent evaluation corpus.

### What changed by class?

FinBERT correctly classified 263 of 287 neutral sentences after fine-tuning, up from 246. Correct classifications fell from 126 to 119 of 136 positive sentences and from 60 to 57 of 61 negative sentences.

For the negative class, precision rose from 81.1% to 89.1% as the number of positive or neutral sentences misclassified as negative fell from 14 to 7. Recall fell from 98.4% to 93.4% as the number of missed negative sentences rose from 1 to 4.

![Confusion matrices for TF-IDF and both versions of FinBERT](results/figures/confusion_matrices.png)

[Full metrics](results/metrics/model_comparison.json) · [Error counts and examples](results/metrics/error_analysis.json)

## Data and methods

The experiment used the `sentences_50agree` subset of [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank). Of 4,846 sentences, 4,838 remained after cleaning and keeping the first occurrence of each distinct text. This rule also applied to the two duplicate groups with conflicting labels. A stratified split by sentiment (`seed=42`) assigned 3,870 sentences to training, 484 to validation, and 484 to testing. [Dataset statistics](results/metrics/dataset_audit.json)

- **Majority baseline** assigned every sentence the most frequent training label, neutral.
- **TF-IDF + Logistic Regression** used unigrams and bigrams. The model with `C=2.0` achieved the highest validation Macro F1 among the values tested.
- **FinBERT** was evaluated as released by ProsusAI and after further fine-tuning on the training split. Of three epochs, the first yielded the highest validation Macro F1 (0.8695). The test results use that checkpoint. [Training history](results/metrics/training_history.json) · [Experiment settings](configs/experiment.yaml)

## Running the project

From the repository root, create an environment with Python 3.10 or later and run the tests.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

### Score headlines

This command runs `ProsusAI/finbert` on [six sample headlines](data/sample/sample_news_headlines.csv). The output CSV includes the predicted class, class probabilities, and a sentiment score calculated as `P(positive) − P(negative)`.

```bash
python scripts/predict.py \
  --input data/sample/sample_news_headlines.csv \
  --output data/output/sample_scored.csv \
  --model ProsusAI/finbert
```

### Train and evaluate the models

`run_experiments.py` reads `data/archive/all_data.csv` if present. Otherwise, it loads Financial PhraseBank from Hugging Face. These commands update the files in `results/metrics/` and `results/figures/`.

```bash
python scripts/run_experiments.py
python scripts/generate_figures.py
```

Training saves the selected model to `models/finbert_sentiment/`. To score headlines with it, use `--model models/finbert_sentiment` in the prediction command above.

## ETF return direction

The [original study](https://github.com/r13323038/News_Sentiment_Analysis/blob/64fdc12fbf68ca1750e9378f7858632f61650405/notebooks/04_analysis.ipynb) examined news sentiment and the direction of daily returns for QQQ, SPY, DIA, and IWM. It used the same 20 trading days for estimation and evaluation, so the results describe in-sample fit.

The [current notebook](notebooks/04_analysis.ipynb) uses a revised procedure for assigning headlines to trading days. The repository does not include the original news data, and the regressions have not been re-estimated with the revised procedure.
