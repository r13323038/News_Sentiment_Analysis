# Data Directory

Full raw news archives and locally cached benchmark datasets are excluded from version control via `.gitignore`.

## Directory Layout

- `data/sample/sample_news_headlines.csv`: Small synthetic/illustrative headline sample for quick-start inference smoke tests. Not used for any reported research metrics.
- `data/archive/all_data.csv` *(optional local copy, gitignored)*: Financial PhraseBank (`sentences_50agree`, 4,846 rows). If absent locally, `scripts/run_experiments.py` automatically downloads `takala/financial_phrasebank` (`sentences_50agree`) using `huggingface_hub.hf_hub_download`.
- `data/news_data/*.csv` *(gitignored)*: Daily news CSVs collected by `notebooks/01_scraper.ipynb`.
- `data/output/sentiment_data.csv` *(gitignored)*: Scored headlines from `notebooks/03_inference.ipynb`. The CLI writes to the path specified by `--output`.

## Licensing Note

- **Financial PhraseBank** (Malo et al., 2014) is distributed under **CC BY-NC-SA 3.0**. Do not redistribute the full dataset in this repository without adhering to its license terms.
- **Yahoo Finance / Google News** headlines are subject to the respective publishers' terms of service and are not redistributed here.
