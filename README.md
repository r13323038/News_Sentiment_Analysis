# Financial news sentiment analysis with FinBERT

English · [繁體中文](README.zh-TW.md)

How does further fine-tuning change the way FinBERT classifies financial news? This study compares four classifiers on English financial sentences and examines how their predictions differ across sentiment classes and levels of annotator agreement.

On the same 484 test sentences, **fine-tuning corrected 21 predictions and introduced 14 new errors**. Accuracy rose from 89.26% to 90.70%. The gain came from better recognition of neutral sentences, while recall fell for both positive and negative sentences.

## Data and methods

The experiment uses [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (`sentences_50agree`). After cleaning the text, we kept the first occurrence of each sentence, including two with conflicting labels. This left 4,838 of 4,846 sentences. We stratified by sentiment with `seed=42`.

```mermaid
flowchart LR
    A["4,838 unique sentences"] --> B["Training<br/>3,870"]
    A --> C["Validation<br/>484"]
    A --> D["Test<br/>484"]
    B --> E["Train models"]
    C --> F["Select C and checkpoint"]
    E --> F
    F --> G["Compare four classifiers"]
    D --> G
    G --> H["Analyze errors"]
```

The majority baseline always predicts neutral. We used validation Macro F1 to select the regularization parameter for TF-IDF + Logistic Regression (`C=2.0`) and the FinBERT checkpoint (epoch 1 of 3).

[Dataset statistics](results/metrics/dataset_audit.json) · [Training history](results/metrics/training_history.json) · [Methods and settings](docs/methodology.md)

## Classification results

The [released FinBERT model](https://huggingface.co/ProsusAI/finbert) was already fine-tuned on Financial PhraseBank. These results describe one split of the same corpus. We did not evaluate on an independent dataset.

| Model | Accuracy | Macro F1 | Positive F1 | Negative F1 | Neutral F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.5930 | 0.2482 | 0.0000 | 0.0000 | 0.7445 |
| TF-IDF + Logistic Regression | 0.7603 | 0.7096 | 0.6716 | 0.6281 | 0.8290 |
| Original FinBERT | 0.8926 | 0.8867 | 0.8601 | 0.8889 | 0.9111 |
| Fine-tuned FinBERT | 0.9070 | 0.8997 | 0.8561 | 0.9120 | 0.9310 |

[Full metrics](results/metrics/model_comparison.csv) · [F1 by class](results/figures/per_class_f1.png)

## Error analysis

### Changes after fine-tuning

Both versions classified 418 sentences correctly and missed 31. Of the 52 original errors, fine-tuning corrected 21. Of the 432 originally correct predictions, 14 became errors.

Correct classifications rose from 246 to 263 for neutral sentences, fell from 126 to 119 for positive sentences, and fell from 60 to 57 for negative sentences. Confusion between positive and neutral accounted for 34 of the 45 errors after fine-tuning.

**Why did negative F1 rise?** The number of sentences incorrectly classified as negative fell from 14 to 7. Precision rose from 81.1% to 89.1%, while recall fell from 98.4% to 93.4% among the 61 negative sentences.

![Confusion matrices for logistic regression and both FinBERT models](results/figures/confusion_matrices.png)

### Annotator agreement

Financial PhraseBank provides four overlapping subsets. We assigned each sentence and its reference label to the strictest subset containing that pair. Each row below counts a distinct group. The names refer to source files, not individual vote percentages.

| Group | Sentences | Original accuracy (errors) | Fine-tuned accuracy (errors) |
| --- | ---: | ---: | ---: |
| AllAgree | 214 | 97.66% (5) | 98.13% (4) |
| 75Agree | 117 | 92.31% (9) | 95.73% (5) |
| 66Agree | 79 | 83.54% (13) | 83.54% (13) |
| 50Agree | 74 | 66.22% (25) | 68.92% (23) |

Both models had lower accuracy in groups with lower agreement. The 50Agree group accounted for **15.3% of test sentences and 51.1% of errors** after fine-tuning. These counts describe the distribution of errors. They do not identify the cause of any individual error.

[Paired outcomes, group counts and misclassified sentences](results/metrics/error_analysis.json)

## Historical ETF study

A [separate notebook](https://github.com/r13323038/News_Sentiment_Analysis/blob/64fdc12fbf68ca1750e9378f7858632f61650405/notebooks/04_analysis.ipynb) examined news sentiment and daily return direction for QQQ, SPY, DIA and IWM. It used the same 20 trading days for estimation and evaluation. The results measure in-sample fit.

The [current notebook](notebooks/04_analysis.ipynb) assigns headlines to trading days differently. The original news archive is absent from this repository. The historical regressions have not been rerun with the revised procedure. [Historical results and timing conventions](docs/market-analysis.md)

## Run the project

From the repository root, use Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

### Score six sample headlines

The [sample CSV](data/sample/sample_news_headlines.csv) contains synthetic headlines. Each output row includes the predicted class, class probabilities and the sentiment score `P(positive) − P(negative)`.

```bash
python scripts/predict.py \
  --input data/sample/sample_news_headlines.csv \
  --output data/output/sample_scored.csv \
  --model ProsusAI/finbert
```

### Run the benchmark

These commands train and evaluate the models and overwrite the metrics and figures in `results/`. The first run requires access to Hugging Face for uncached files.

```bash
python scripts/run_experiments.py --phrasebank
python scripts/generate_figures.py
```

Use `--model models/finbert_sentiment` with the prediction command to score headlines with the selected checkpoint. Add `--skip-finetune` to the benchmark command to evaluate only the two baselines and the released FinBERT model.

Without `--phrasebank`, a local `data/archive/all_data.csv` takes precedence. Local CSV runs omit agreement groups because the CSV lacks subset membership. [Data formats](data/README.md)
