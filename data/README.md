# Data Directory

Full news archives and benchmark corpus files are excluded from version control via `.gitignore`.

## Directory Layout

- `data/sample/sample_news_headlines.csv`: 6 synthetic headlines for CLI inference smoke testing (`scripts/predict.py`). Not used for any benchmark or market metrics.
- `data/archive/all_data.csv` *(optional local copy, gitignored)*: Headerless `sentiment,text` CSV of Financial PhraseBank (`sentences_50agree`, 4,846 rows). When absent locally, `finbert_analysis.data.load_financial_phrasebank` downloads `FinancialPhraseBank-v1.0.zip` from `takala/financial_phrasebank` on Hugging Face Hub via `huggingface_hub`.
- `data/news_data/*.csv` *(gitignored)*: Daily news CSVs produced by `notebooks/01_scraper.ipynb`.
- `data/output/sentiment_data.csv` *(gitignored)*: Scored headline CSV produced by `scripts/predict.py` or `notebooks/03_inference.ipynb`.

## Licensing

- **Financial PhraseBank** (Malo et al., 2014) is licensed under **CC BY-NC-SA 3.0** and is not redistributed in this repository.
- **News Headlines** collected via Google News / Yahoo Finance are subject to the respective publishers' terms of service and are not redistributed here.
