# Financial News Sentiment Analysis with FinBERT

Fine-tuning, baseline benchmarking, error analysis, and exploratory market direction modeling for financial news sentiment.

[English](README.md) · [繁體中文](README.zh-TW.md)

## 1. Overview

This repository investigates financial sentiment classification using domain-pretrained transformers (`ProsusAI/finbert`) and examines how headline-level sentiment scores can be aggregated into trading-day features for U.S. equity ETFs (`QQQ`, `SPY`, `DIA`, `IWM`).

The primary research focus is **Financial NLP**: dataset auditing, deduplication before splitting, native label-mapping preservation, benchmark comparisons against classical baselines, and structured error analysis. The secondary component preserves an **exploratory market-direction study** using dynamic logistic regression, with corrected U.S. trading-day time alignment and explicit disclosure of small-sample and in-sample limitations.

## 2. Key Findings

`ProsusAI/finbert` was previously fine-tuned on Financial PhraseBank. These results describe one split with possible prior exposure to test sentences. The differences have not been tested for statistical significance.

- **Model Benchmark (`Financial PhraseBank`, `sentences_50agree`, `N_test = 484`):**
  - `Fine-tuned FinBERT` achieved **0.9070 Accuracy** and **0.8997 Macro F1**, outperforming `Original FinBERT` (**0.8926 Accuracy**, **0.8867 Macro F1**), `TF-IDF + Logistic Regression` (**0.7603 Accuracy**, **0.7096 Macro F1**), and the `Majority Baseline` (**0.5930 Accuracy**, **0.2482 Macro F1**).
  - Fine-tuning reduced total test errors from **52 (10.74%)** to **45 (9.30%)**, improving `Negative F1` (`0.8889 -> 0.9120`) and `Neutral F1` (`0.9111 -> 0.9310`), while `Positive F1` shifted slightly (`0.8601 -> 0.8561`). The model correctly classified 17 more neutral sentences, 7 fewer positive sentences and 3 fewer negative sentences.
- **Error Structure:** `neutral <-> positive` confusion accounts for **75.6% (34/45)** of Fine-tuned FinBERT's test errors. The examples below illustrate possible explanations. We did not code causes for all errors.
- **Exploratory Market Analysis (Original Saved Run):** Across 20 daily observations, the saved exploratory Dynamic Logit model reported **65% in-sample accuracy** for `QQQ` against a **55% majority baseline** (mean sentiment `p = 0.091`). Because the model was fit and evaluated on the same 20 observations, this is strictly an in-sample exploratory finding and does not establish out-of-sample predictive power.

## 3. Research Pipeline

```mermaid
flowchart LR
    A["Financial PhraseBank<br/>(4,846 rows)"] --> B["Audit & Deduplicate<br/>(4,838 unique)"]
    B --> C["Stratified Split<br/>80 / 10 / 10 (seed=42)"]
    C --> D["Baselines<br/>Majority & TF-IDF+LogReg"]
    C --> E["Original FinBERT<br/>(ProsusAI/finbert)"]
    C --> F["Fine-tuned FinBERT<br/>(Native Label Mapping)"]
    D --> G["Evaluation & Error Analysis<br/>(results/metrics/)"]
    E --> G
    F --> G
    F --> H["Single-Pass Batch Inference<br/>(News Headlines)"]
    H --> I["US ET Trading-Day Alignment<br/>(16:00 ET & Holidays)"]
    I --> J["Exploratory Dynamic Logit<br/>(QQQ / SPY / DIA / IWM)"]
```

## 4. Dataset

- **Source:** Financial PhraseBank (`sentences_50agree`, Malo et al., 2014), loaded via Hugging Face Hub (`takala/financial_phrasebank`) or local CSV (`data/archive/all_data.csv`).
- **License:** CC BY-NC-SA 3.0. Full dataset files are excluded from version control via `.gitignore`.
- **Audit Summary (`results/metrics/dataset_audit.json`):**
  - Raw rows: **4,846** (`neutral`: 2,879 / 59.41%; `positive`: 1,363 / 28.13%; `negative`: 604 / 12.46%).
  - Missing values: **0**.
  - Exact duplicate texts: **8 duplicate rows** (16 rows across duplicate groups, including **2 texts with conflicting labels**).
  - Exact-text split (first occurrence retained, including conflicting labels): Exact duplicates are removed *before* stratified splitting (`seed=42`), yielding **3,870 train / 484 validation / 484 test** with **0 text overlap** across partitions.
- **Potential Data Overlap:** `ProsusAI/finbert` was originally fine-tuned on Financial PhraseBank (Araci, 2019). Therefore, test metrics on this dataset cannot be treated as a strictly independent out-of-domain generalization estimate.

![Dataset Class Distribution](results/figures/dataset_distribution.png)

## 5. Methodology

- **Native Label Mapping:** `ProsusAI/finbert` defines `0: positive`, `1: negative`, `2: neutral` in its Hugging Face `config.json`. All training, evaluation, and inference code dynamically reads `LabelMapping.from_model_config(model.config)` rather than hardcoding class indices or overwriting config mappings after loading pretrained weights.
- **Baselines:**
  - `Majority Baseline`: Predicts the most frequent training class (`neutral`).
  - `TF-IDF + Logistic Regression`: Unigram + bigram TF-IDF (`max_features=15,000`, `sublinear_tf=True`) with class-balanced Logistic Regression, selecting regularization strength `C` on validation Macro F1 (`best_C = 2.0`).
- **FinBERT Fine-tuning:** `ProsusAI/finbert` fine-tuned for 3 epochs (`lr=2e-5`, `weight_decay=0.01`, `warmup_ratio=0.1`, `batch_size=16`, `max_length=128`, dynamic padding via `DataCollatorWithPadding`, best checkpoint selected by validation Macro F1).
- **Sentiment Score:** Single-pass batch inference (`model.eval()`, `torch.inference_mode()`) outputs class probabilities and a continuous score:
  $$S_i = P(\text{positive} \mid x_i) - P(\text{negative} \mid x_i) \in [-1, 1]$$
- **Temporal Alignment:** Headlines with timestamps are converted to US Eastern Time (`America/New_York`). Articles published before 16:00 ET on a US trading day map to that day; articles at/after 16:00 ET, on weekends, or on NYSE/NASDAQ holidays map to the next trading day. Date-only records conservatively map to the next trading day without an extra `.shift(1)`.

## 6. Experimental Results

All metrics below were generated by `scripts/run_experiments.py` on the identical held-out test split (`N = 484`, `seed = 42`) and saved in `results/metrics/model_comparison.csv`.

| Model | Accuracy | Macro F1 | Weighted F1 | Positive F1 | Negative F1 | Neutral F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority Baseline | 0.5930 | 0.2482 | 0.4415 | 0.0000 | 0.0000 | 0.7445 |
| TF-IDF + Logistic Regression | 0.7603 | 0.7096 | 0.7595 | 0.6716 | 0.6281 | 0.8290 |
| Original FinBERT (`ProsusAI/finbert`) | 0.8926 | 0.8867 | 0.8940 | 0.8601 | 0.8889 | 0.9111 |
| Fine-tuned FinBERT | 0.9070 | 0.8997 | 0.9075 | 0.8561 | 0.9120 | 0.9310 |

![Model Performance Comparison](results/figures/model_comparison.png)

![Per-Class F1 Comparison](results/figures/per_class_f1.png)

![Confusion Matrices](results/figures/confusion_matrices.png)

## 7. Error Analysis

Confusion counts and the 15 highest-confidence errors per FinBERT model are saved in `results/metrics/error_analysis.json`.

- **Confusion Shifts:** Original FinBERT produced `30` `neutral -> positive` and `11` `neutral -> negative` errors. Fine-tuning cut these to `20` and `4` respectively, improving Neutral and Negative F1, while `positive -> neutral` errors rose from `7` to `14`.
- **High-Confidence Failure Modes:**
  1. **Mixed-signal financial reports:** Sentences reporting declining operating profit alongside rising net sales are labeled `neutral` under 50% annotator agreement, but both FinBERT models predict `negative` with >0.97 confidence.
  2. **Factual volume/macro growth:** Industry-level import or demand statistics (e.g., raw material volume increases) trigger high-confidence `positive` predictions despite neutral ground-truth labels.
  3. **Negation of negative events:** Statements confirming that jobs will *not* be relocated are labeled `positive` by annotators but predicted `neutral` (`0.96` confidence) by Fine-tuned FinBERT.
  4. **Annotator boundary noise:** Because `sentences_50agree` includes sentences with partial human disagreement, annotator disagreement may contribute to errors. Individual votes were unavailable for this analysis.

## 8. Exploratory Market Analysis

The original notebook (`notebooks/04_analysis.ipynb`, saved plots preserved in `notebooks/plots/`) evaluated an in-sample Dynamic Logistic Regression on 20 daily observations (`2025-11` to `2025-12`) across four U.S. equity ETFs:

| ETF | Market Exposure | Observations | In-Sample Accuracy | Majority Baseline | Mean Sentiment Coef. | p-value |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| QQQ | Nasdaq-100 | 20 | 65% | 55% | 14.61 | 0.091 |
| SPY | S&P 500 | 20 | 65% | 60% | 14.62 | 0.107 |
| DIA | Dow Jones | 20 | 60% | 55% | 9.06 | 0.197 |
| IWM | Russell 2000 | 20 | 60% | 60% | 7.99 | 0.281 |

These figures come from the [original notebook](https://github.com/r13323038/News_Sentiment_Analysis/blob/64fdc12fbf68ca1750e9378f7858632f61650405/notebooks/04_analysis.ipynb). The original news CSV was unavailable, so the regression was not rerun with the revised alignment. The refactored `finbert_analysis.market_analysis` module fixes the earlier double-lag bug, unifies log-return computation, and adds US Eastern Time + exchange-holiday alignment for future larger-sample studies.

## 9. Limitations

- **Calendar and timing:** The default holiday list covers 2024–2026 and uses a fixed 16:00 ET close, including on early-close days. Intraday news can arrive after the return interval begins, so same-day results describe association.

- **Pretraining / Fine-tuning Overlap:** `ProsusAI/finbert` was already fine-tuned on Financial PhraseBank; benchmark results do not measure zero-shot generalization to unseen financial domains.
- **Dataset Size & Imbalance:** Financial PhraseBank (`sentences_50agree`) contains 4,838 unique sentences with only 12.5% negative examples.
- **Small Market Sample & In-Sample Fit:** The 20-day ETF regression is too small for chronological walk-forward validation and lacks statistical power (all four mean sentiment p-values exceed 0.05; no multiple-testing correction).
- **News Timestamp Availability:** Google News search dates do not guarantee exact article publication timestamps.
- **No Trading Backtest:** Classification accuracy does not account for transaction costs, slippage, or risk-adjusted returns.

## 10. Quick Start

```bash
git clone https://github.com/r13323038/News_Sentiment_Analysis.git
cd News_Sentiment_Analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps

# 1. Run unit tests (offline, no GPU required)
pytest -v

# 2. Run full benchmark (downloads Financial PhraseBank & ProsusAI/finbert)
python scripts/run_experiments.py

# 3. Regenerate research figures from saved metrics
python scripts/generate_figures.py

# 4. Run single-pass batch inference on sample headlines
python scripts/predict.py \
  --input data/sample/sample_news_headlines.csv \
  --output data/output/sample_scored.csv \
  --model ProsusAI/finbert
```

## 11. Repository Structure

```text
News_Sentiment_Analysis/
├── configs/experiment.yaml          # Experiment hyperparameters & paths
├── data/
│   ├── README.md                    # Data provenance & licensing notes
│   └── sample/                      # Small synthetic sample for smoke tests
├── docs/methodology.md              # Detailed methodology & alignment rules
├── notebooks/                       # Research notebooks (01–04) & saved plots
├── results/
│   ├── metrics/                     # Verified JSON/CSV benchmark & error logs
│   └── figures/                     # Generated publication-quality figures
├── scripts/                         # CLI entry points (experiments, predict, figures)
├── src/finbert_analysis/            # Modular Python package
└── tests/                           # Unit tests (pytest)
```

## 12. Reproducibility

- **Environment:** Python 3.13.2, PyTorch 2.16.0 (Apple Silicon MPS), Transformers 5.27.1, scikit-learn 1.10.0.
- **Seed:** `seed = 42` across Python, NumPy, PyTorch, stratified splitting, and Hugging Face `Trainer`.
- **Hardware:** Benchmarks and 3-epoch FinBERT fine-tuning completed locally on Apple Silicon MPS (~13 minutes). CPU execution is supported via `--skip-finetune` or smaller batch sizes.

## 13. References

1. Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*. arXiv:1908.10063.
2. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT.
3. Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts*. JASIST, 65(4), 782–796.
4. ProsusAI/finbert Model Card: https://huggingface.co/ProsusAI/finbert
