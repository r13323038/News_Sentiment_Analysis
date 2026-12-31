# Methodology

## 1. Scope

This package implements two components:

1. **Financial Sentiment Classification:** Benchmarking majority, `TF-IDF + Logistic Regression`, pretrained `ProsusAI/finbert`, and fine-tuned `ProsusAI/finbert` on deduplicated Financial PhraseBank (`sentences_50agree`).
2. **Headline Inference & Market Alignment:** Single-pass batch scoring of financial headlines, `America/New_York` trading-session alignment, and exploratory dynamic logistic regression on daily ETF return directions (`QQQ`, `SPY`, `DIA`, `IWM`).

## 2. Dataset Provenance and In-Corpus Disclosure

- **Corpus:** Financial PhraseBank v1.0 (`sentences_50agree`, 4,846 rows; Malo et al., 2014).
- **Deduplication Before Split:** Exact string duplicates (8 rows across 8 repeated sentences, including 2 sentences with conflicting `neutral`/`positive` labels) are removed via `drop_duplicates(subset=["text"], keep="first")` prior to stratified 80/10/10 splitting (`seed = 42`), yielding 3,870 train, 484 validation, and 484 test sentences with zero exact-text overlap across splits.
- **In-Corpus Pretraining:** `ProsusAI/finbert` was fine-tuned on Financial PhraseBank by Araci (2019) without published split indices. Metrics on Financial PhraseBank therefore measure in-corpus performance rather than external out-of-domain generalization.

## 3. Label Mapping & Sentiment Score

`ProsusAI/finbert` defines the following mapping in its Hugging Face `config.json`:

- `0 -> positive`
- `1 -> negative`
- `2 -> neutral`

Earlier notebook code overwrote `model.config.id2label` and `model.config.label2id` to `{0: negative, 1: neutral, 2: positive}` after loading pretrained weights, misaligning the pretrained classification head at initialization. `LabelMapping.from_model_config(model.config)` instead reads class indices dynamically from `model.config` and computes the continuous sentiment score as:

$$
S_i = P(\text{positive} \mid x_i) - P(\text{negative} \mid x_i) \in [-1, 1]
$$

## 4. Trading-Day Alignment Specification

`finbert_analysis.market_analysis` aligns news records to NYSE/NASDAQ trading days (2024–2026 holiday table, fixed `16:00 ET` close):

- **Records with publication timestamps:** Converted to `America/New_York` (timezone-naive timestamps are interpreted as `America/New_York`). Timestamps strictly before `16:00 ET` on a trading day map to that trading day $t$; timestamps at or after `16:00 ET`, on weekends, or on market holidays map to the next trading day $t+1$.
- **Date-only fallback:** When a row lacks a valid publication timestamp and provides only a calendar `search_date`, it maps to the next trading day $t+1$.
- **Contemporaneous vs. Predictive Alignment:** A `16:00 ET` cutoff groups `(t-1 16:00 ET, t 16:00 ET)` into trading session $t$, which includes day-$t$ regular trading hours (`09:30–16:00 ET`). Merging session-$t$ sentiment directly with day-$t$ close-to-close return $r_t$ measures contemporaneous session association; strictly forecasting $r_t$ using information available at day-$(t-1)$ close requires lagging the `16:00 ET` session feature by one trading day.
