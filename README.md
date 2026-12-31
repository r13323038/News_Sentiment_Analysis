# Financial News Sentiment Analysis with FinBERT

Benchmark evaluation of `ProsusAI/finbert` on Financial PhraseBank, single-pass headline inference, and exploratory daily market-direction modeling for U.S. equity ETFs.

[English](README.md) · [繁體中文](README.zh-TW.md)

## 1. Overview

This repository implements a modular Python pipeline (`finbert_analysis`) for two tasks:

1. **Financial Sentiment Classification:** Auditing and deduplicating Financial PhraseBank (`sentences_50agree`), preserving `ProsusAI/finbert`'s native label mapping, benchmarking classical and transformer models on an identical stratified split, and stratifying test errors by human annotator agreement tiers.
2. **Headline Inference & Exploratory Market Analysis:** Converting financial news headlines into continuous sentiment scores, aligning articles to U.S. equity trading sessions (`America/New_York`), and fitting exploratory dynamic logistic regressions on daily ETF return directions (`QQQ`, `SPY`, `DIA`, `IWM`).

## 2. Key Findings

- **Classification Benchmark (`Financial PhraseBank`, `sentences_50agree`, `N_test = 484`, `seed = 42`):**
  - `Fine-tuned FinBERT` achieved **0.9070 Accuracy** and **0.8997 Macro F1**, compared with **0.8926 Accuracy / 0.8867 Macro F1** for `Original FinBERT`, **0.7603 Accuracy / 0.7096 Macro F1** for `TF-IDF + Logistic Regression`, and **0.5930 Accuracy / 0.2482 Macro F1** for the `Majority Baseline`.
  - Fine-tuning reduced test misclassifications from **52 (10.74%)** to **45 (9.30%)**: correct `neutral` predictions increased by 17 (`246 -> 263`), while correct `positive` and `negative` predictions changed by `-7` (`126 -> 119`) and `-3` (`60 -> 57`), raising `Neutral F1` (`0.9111 -> 0.9310`) and `Negative F1` (`0.8889 -> 0.9120`) while `Positive F1` moved from `0.8601` to `0.8561`.
- **Error Structure & Annotator Agreement:**
  - **75.6% (34/45)** of `Fine-tuned FinBERT` errors occur between `neutral` and `positive` (`20` `neutral -> positive`, `14` `positive -> neutral`).
  - Test accuracy tracks Financial PhraseBank's human annotator agreement tiers monotonically: `Fine-tuned FinBERT` reaches **98.13% accuracy (4 errors / 214 sentences)** on the `100%` agreement subset versus **68.92% accuracy (23 errors / 74 sentences)** on the `50–65%` agreement subset (**51.1%** of all test errors fall inside the lowest-agreement **15.3%** of sentences).
- **Exploratory Market Direction (`notebooks/04_analysis.ipynb`, 20 trading days):**
  - In the saved December 2025 run (`N = 20` trading days), the Dynamic Logit specification recorded **65% in-sample accuracy** on `QQQ` versus a **55% majority-class baseline** (mean sentiment coefficient `14.61`, `p = 0.091`). Because estimation and classification were performed on the same 20 observations, these numbers are strictly descriptive in-sample fits.

## 3. Architecture & Workflows

```mermaid
flowchart TB
    subgraph W1["1. Sentiment Classification Benchmark (scripts/run_experiments.py)"]
        A["Financial PhraseBank<br/>(4,846 raw -> 4,838 unique)"] --> B["Stratified Split 80/10/10<br/>(3,870 / 484 / 484, seed=42)"]
        B --> C["Baselines<br/>Majority & TF-IDF + LogReg"]
        B --> D["Original FinBERT<br/>(ProsusAI/finbert)"]
        B --> E["Fine-tuned FinBERT<br/>(3 epochs, native label map)"]
        C --> F["Metrics, Agreement-Tier Breakdown & Figures<br/>(results/metrics/ & results/figures/)"]
        D --> F
        E --> F
    end

    subgraph W2["2. Headline Inference & Market Modeling (scripts/predict.py, notebooks/01-04)"]
        G["News Headlines CSV"] --> H["Single-Pass Batch Inference<br/>(labels, probabilities, score)"]
        H --> I["US Trading-Day Alignment<br/>(16:00 ET cutoff & NYSE holidays)"]
        I --> J["Daily Sentiment Features &<br/>Exploratory Dynamic Logit"]
    end
```

## 4. Dataset

- **Source:** Financial PhraseBank v1.0 (`sentences_50agree`, Malo et al., 2014), loaded from `data/archive/all_data.csv` when present locally or downloaded from `takala/financial_phrasebank` (`FinancialPhraseBank-v1.0.zip`) on Hugging Face Hub.
- **License:** CC BY-NC-SA 3.0. Raw corpus archives are excluded from version control via `.gitignore`.
- **Audit Summary (`results/metrics/dataset_audit.json`):**
  - Raw rows: **4,846** (`neutral`: 2,879 / 59.41%; `positive`: 1,363 / 28.13%; `negative`: 604 / 12.46%).
  - Missing text or label values: **0**.
  - Duplicate sentences: **8 repeated sentences** (16 rows total), including **2 sentences with conflicting `neutral` / `positive` labels** in the raw file.
  - Deduplication & split: Exact text duplicates are deduplicated (`keep="first"`) prior to stratified splitting (`seed = 42`), yielding **3,870 train / 484 validation / 484 test** sentences with **0 exact-text overlap** across partitions.
- **In-Corpus Pretraining:** `ProsusAI/finbert` was fine-tuned on Financial PhraseBank by Araci (2019), and its original train/test split indices were not published. Benchmark metrics on Financial PhraseBank therefore measure **in-corpus performance**, not external out-of-domain generalization.

![Dataset Class Distribution](results/figures/dataset_distribution.png)

## 5. Methodology

- **Native Label Mapping:** `ProsusAI/finbert` defines `0: positive`, `1: negative`, `2: neutral` in `config.json`. `LabelMapping.from_model_config(model.config)` reads this mapping dynamically across training, evaluation, and inference instead of hardcoding indices or overwriting `model.config` after loading pretrained weights.
- **Models Evaluated:**
  - `Majority Baseline`: Predicts the most frequent training class (`neutral`).
  - `TF-IDF + Logistic Regression`: 1–2 gram TF-IDF (`max_features=15,000`, `min_df=2`, `sublinear_tf=True`) with class-balanced Logistic Regression; regularization `C` is selected by validation Macro F1 over `{0.25, 1.0, 2.0, 4.0}` (`best_C = 2.0`, validation Macro F1 `0.7183`).
  - `Original FinBERT`: Pretrained `ProsusAI/finbert` evaluated directly without weight updates.
  - `Fine-tuned FinBERT`: `ProsusAI/finbert` fine-tuned for 3 epochs (`lr = 2e-5`, `weight_decay = 0.01`, linear warmup over 10% of total steps, `train_batch_size = 16`, `max_length = 128`, dynamic padding via `DataCollatorWithPadding`). Epoch 1 achieved the highest validation Macro F1 (`0.8695`, `eval_loss = 0.3176`, compared with `0.8456` at Epoch 2 and `0.8670` at Epoch 3; see `results/metrics/training_history.json`), so `load_best_model_at_end=True` selected the Epoch 1 checkpoint for test evaluation.
- **Continuous Sentiment Score:** `SentimentPredictor` runs a single forward pass under `model.eval()` and `torch.inference_mode()`, validating that class probabilities sum to `1.0` and computing:
  $$S_i = P(\text{positive} \mid x_i) - P(\text{negative} \mid x_i) \in [-1, 1]$$
- **Trading-Day Alignment (`finbert_analysis.market_analysis`):** Publication timestamps are converted to `America/New_York` (timezone-naive timestamps are interpreted as `America/New_York`) and partitioned at the `16:00 ET` close against the 2024–2026 NYSE/NASDAQ holiday calendar. Articles before `16:00 ET` on a trading day map to that trading day; articles at or after `16:00 ET`, on weekends, or on holidays map to the next trading day. Records containing only a calendar `search_date` map to the next trading day without an additional `.shift(1)`.

## 6. Experimental Results

All metrics below are generated by `scripts/run_experiments.py` on the held-out test split (`N = 484`, `seed = 42`) and stored in `results/metrics/model_comparison.csv`.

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

Full confusion counts, agreement-tier breakdowns, and the top-15 highest-confidence misclassifications per model are saved in `results/metrics/error_analysis.json`.

### 7.1 Confusion Matrix Shifts

- `Original FinBERT` (`52` errors): `neutral -> positive` (`30`), `neutral -> negative` (`11`), `positive -> neutral` (`7`), `positive -> negative` (`3`), `negative -> positive` (`1`).
- `Fine-tuned FinBERT` (`45` errors): `neutral -> positive` (`20`), `positive -> neutral` (`14`), `neutral -> negative` (`4`), `positive -> negative` (`3`), `negative -> positive` (`3`), `negative -> neutral` (`1`).
- For the minority `negative` class (`N = 61`), false positives dropped from `14` (`11` neutral + `3` positive) to `7` (`4` neutral + `3` positive), raising `negative` precision from `0.8108` to `0.8906` while recall moved from `0.9836` (`60/61`) to `0.9344` (`57/61`).

### 7.2 Accuracy by Human Annotator Agreement Tier

Cross-referencing the 484 test sentences against Financial PhraseBank's four official agreement subsets (`Sentences_AllAgree`, `75Agree`, `66Agree`, `50Agree`) shows that error rates scale directly with human annotator disagreement:

| Annotator Agreement Tier | Test Sentences (`N`) | Original FinBERT Accuracy (Errors) | Fine-tuned FinBERT Accuracy (Errors) |
| --- | ---: | ---: | ---: |
| 100% (`Sentences_AllAgree`) | 214 | 0.9766 (5) | 0.9813 (4) |
| 75–99% | 117 | 0.9231 (9) | 0.9573 (5) |
| 66–74% | 79 | 0.8354 (13) | 0.8354 (13) |
| 50–65% | 74 | 0.6622 (25) | 0.6892 (23) |
| **Total (`sentences_50agree`)** | **484** | **0.8926 (52)** | **0.9070 (45)** |

### 7.3 High-Confidence Misclassified Examples (`Fine-tuned FinBERT`)

| Test Index | Agreement Tier | True Label | Predicted | Confidence | Sentence Characteristics |
| ---: | --- | --- | --- | ---: | --- |
| 398 | 66–74% | `positive` | `neutral` | 0.9841 | Reports newspaper readership size and >40% regional consumer reach without explicit financial profit terms. |
| 389 | 50–65% | `neutral` | `positive` | 0.9776 | Reports a 15% year-over-year increase in Finnish roundwood import volume. |
| 244 | 50–65% | `neutral` | `negative` | 0.9764 | Reports operating profit decreasing alongside net sales increasing over the same 12-month period. |
| 248 | 50–65% | `positive` | `neutral` | 0.9627 | States a negated adverse outcome (*"Jobs will not be transferred from Finland, however."*). |

## 8. Exploratory Market Analysis

The saved historical study in `notebooks/04_analysis.ipynb` (figures preserved in `notebooks/plots/`) fitted an in-sample Dynamic Logistic Regression across 20 trading days (November–December 2025) for four U.S. equity ETFs:

$$\log\frac{P(Y_t = 1)}{1 - P(Y_t = 1)} = \alpha + \beta_1 \text{AvgSentiment}_{t-1} + \beta_2 \text{StdSentiment}_{t-1} + \gamma r_{t-1}$$

where $Y_t = \mathbb{I}(r_t > 0)$ is the daily close-to-close log-return direction and $r_{t-1}$ is the lagged daily log return (in percentage points):

| ETF | Index Exposure | Observations | In-Sample Accuracy | Majority Baseline | Mean Sentiment Coef. | p-value |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| QQQ | Nasdaq-100 | 20 | 65% | 55% | 14.61 | 0.091 |
| SPY | S&P 500 | 20 | 65% | 60% | 14.62 | 0.107 |
| DIA | Dow Jones | 20 | 60% | 55% | 9.06 | 0.197 |
| IWM | Russell 2000 | 20 | 60% | 60% | 7.99 | 0.281 |

In that original notebook run, headline dates were shifted forward onto weekdays and shifted once more before regression merging. The refactored `finbert_analysis.market_analysis` module removes this double shift, standardizes log-return calculation, and enforces explicit `America/New_York` trading-day alignment.

## 9. Scope & Limitations

- **In-Corpus Evaluation:** Because `ProsusAI/finbert` was originally trained on Financial PhraseBank, benchmark scores on this dataset do not measure zero-shot generalization to external corpora.
- **Class Imbalance & Single Split:** `sentences_50agree` contains 4,838 unique sentences with 12.5% `negative` examples, evaluated here on a single fixed stratified 80/10/10 split (`seed = 42`).
- **Small In-Sample Market Window:** The 20-day ETF regression fits 4 parameters (including intercept) on 20 observations without out-of-sample holdout; all four sentiment p-values exceed `0.05` without multiple-testing adjustment.
- **Contemporaneous vs. Predictive Session Cutoff:** Partitioning timestamps at `16:00 ET` groups `(t-1 16:00 ET, t 16:00 ET)` into session $t$, which overlaps day-$t$ regular trading hours (`09:30–16:00 ET`). Aligning session-$t$ sentiment directly with day-$t$ close-to-close return $r_t$ measures contemporaneous session association; strictly forecasting $r_t$ from day-$(t-1)$ close requires lagging the `16:00 ET` session series by one trading day. The built-in holiday calendar covers 2024–2026 and uses a fixed `16:00 ET` cutoff on early-close sessions.
- **Search Date vs. Publication Timestamp:** Google News query dates do not verify exact article publication timestamps when article-level timestamps are absent.
- **No Portfolio Backtest:** Directional accuracy metrics exclude transaction costs, bid-ask spread, and risk-adjusted return evaluation.

## 10. Quick Start

```bash
git clone https://github.com/r13323038/News_Sentiment_Analysis.git
cd News_Sentiment_Analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# 1. Run unit tests (offline, no GPU required)
pytest -v

# 2. Run benchmark & FinBERT fine-tuning (downloads Financial PhraseBank & ProsusAI/finbert)
python scripts/run_experiments.py

# 3. Regenerate figures from saved JSON metrics
python scripts/generate_figures.py

# 4. Run single-pass batch inference on sample headlines
python scripts/predict.py \
  --input data/sample/sample_news_headlines.csv \
  --output data/output/sample_scored.csv \
  --model ProsusAI/finbert
```

For CPU-only machines, pass `--skip-finetune` to `scripts/run_experiments.py` to evaluate the baselines and pretrained `ProsusAI/finbert` without running 3-epoch fine-tuning.

## 11. Repository Structure

```text
News_Sentiment_Analysis/
├── configs/experiment.yaml          # Experiment seed, split ratios, and hyperparameters
├── data/
│   ├── README.md                    # Data provenance and licensing notes
│   └── sample/                      # 6 synthetic headlines for CLI smoke testing
├── docs/methodology.md              # Label mapping and trading-day alignment specification
├── notebooks/                       # Notebooks (01–04) and saved historical market plots
├── results/
│   ├── metrics/                     # JSON/CSV benchmark metrics and error analysis
│   └── figures/                     # High-resolution benchmark figures
├── scripts/                         # CLI scripts (run_experiments, predict, generate_figures)
├── src/finbert_analysis/            # Core Python package
└── tests/                           # Unit test suite (pytest)
```

## 12. Reproducibility

- **Fixed Seed:** `seed = 42` across Python, NumPy, PyTorch, stratified data splitting, and Hugging Face `Trainer`.
- **Verified Environment:** Python 3.13.2 on macOS Apple Silicon (`mps`), PyTorch 2.16.0, Transformers 5.27.1, scikit-learn 1.10.0, statsmodels 0.15.0 (~13 minutes for full 3-epoch fine-tuning and evaluation).

## 13. References

1. Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*. arXiv:1908.10063.
2. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT.
3. Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts*. JASIST, 65(4), 782–796.
4. ProsusAI/finbert Model Card: https://huggingface.co/ProsusAI/finbert
