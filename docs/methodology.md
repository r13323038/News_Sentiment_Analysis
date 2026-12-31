# Methodology

## 1. Problem Formulation

This repository investigates two connected questions:

1. **Financial Sentiment Classification (Primary Focus):** How effectively can domain-pretrained transformers (`ProsusAI/finbert`) classify financial news sentences into `positive`, `negative`, and `neutral` compared against classical bag-of-words baselines (`TF-IDF + Logistic Regression`) and majority-class baselines?
2. **Exploratory Market Direction Analysis (Secondary Focus):** How can headline-level sentiment scores be aggregated into trading-day features without look-ahead bias, and what are the statistical limitations of fitting dynamic logistic regressions on short daily ETF samples?

## 2. Dataset Provenance and Overlap Disclosure

- **Dataset:** Financial PhraseBank (`sentences_50agree`, 4,846 labeled sentences; Malo et al., 2014).
- **Deduplication Before Split:** Exact duplicate sentences are removed *before* stratified splitting (80% train / 10% validation / 10% test, `seed=42`) to guarantee zero text overlap between training and evaluation partitions.
- **Pretraining / Fine-tuning Overlap:** `ProsusAI/finbert` was originally fine-tuned by Araci (2019) on Financial PhraseBank. Consequently, evaluating `ProsusAI/finbert` (or a further fine-tuned checkpoint) on a split of Financial PhraseBank **cannot** be treated as a strictly independent out-of-domain test. Results should be interpreted as an in-domain benchmark and ablation of fine-tuning behavior rather than a leak-free external generalization estimate.

## 3. Label Mapping & Sentiment Score

`ProsusAI/finbert` uses the native label mapping defined in its Hugging Face `config.json`:

- `0 -> positive`
- `1 -> negative`
- `2 -> neutral`

Earlier versions of this project overwrote `model.config.id2label` and `model.config.label2id` to `{0: negative, 1: neutral, 2: positive}` after loading the pretrained weights, which misaligned the pretrained classification head at initialization. The refactored pipeline always derives `LabelMapping` dynamically from `model.config.id2label` and computes the continuous sentiment score as:

$$
S_i = P(\text{positive} \mid x_i) - P(\text{negative} \mid x_i) \in [-1, 1]
$$

This guarantees consistency across any compatible 3-class sentiment model regardless of its internal class index ordering.

## 4. Temporal Alignment for Market Analysis

The default calendar covers 2024–2026 and ignores early closes. Intraday headlines may arrive after the return interval starts. We study associations with US equity ETF close-to-close returns (`QQQ`, `SPY`, `DIA`, `IWM`):

- **With publication timestamps (naive timestamps assumed US Eastern Time):**
  - News published on a US trading day *before* 16:00 ET is aligned to that same trading day's close-to-close return.
  - News published *at or after* 16:00 ET on a trading day, or on weekends and NYSE/NASDAQ holidays, is aligned to the *next* US trading day.
- **Date-only fallback (no publication timestamp):**
  - When only a calendar search date is available, the entire day is conservatively mapped to the *next* US trading day.
- **No Double Lagging:** Because alignment already assigns each headline to its `target_trading_day`, the regression model does **not** apply an extra `.shift(1)` to the aligned daily sentiment series.
