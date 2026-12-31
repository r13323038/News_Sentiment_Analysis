# News sentiment and ETF return direction

## Historical results

The [original notebook with saved output](https://github.com/r13323038/News_Sentiment_Analysis/blob/64fdc12fbf68ca1750e9378f7858632f61650405/notebooks/04_analysis.ipynb) reports 2,024 news records from November and December 2025. Each logistic regression used 20 daily observations for both estimation and evaluation. These estimates predate the current classification benchmark.

| ETF | In-sample accuracy | Majority baseline | Mean sentiment coefficient | p-value |
| --- | ---: | ---: | ---: | ---: |
| QQQ | 65% | 55% | 14.61 | 0.091 |
| SPY | 65% | 60% | 14.62 | 0.107 |
| DIA | 60% | 55% | 9.06 | 0.197 |
| IWM | 60% | 60% | 7.99 | 0.281 |

The outcome was one for a positive close-to-close return and zero otherwise. The regression summary used an intercept, lagged mean sentiment, lagged sentiment standard deviation and the previous trading day's log return in percentage points. The original notebook assigned daily news to the next weekday, then shifted the aggregated sentiment series by one more row before merging with returns.

The four p-values refer to the mean sentiment coefficient. Each exceeds 0.05. There was no out-of-sample evaluation or trading backtest. The original news CSV is absent from this repository, so the table records only the historical estimates.

## Current procedure

The [current notebook](../notebooks/04_analysis.ipynb) calls the [market analysis module](../src/finbert_analysis/market_analysis.py). It does not apply the historical extra shift.

- Publication timestamps are converted to New York time. Timestamps without a time zone are interpreted as local New York time.
- On a trading day, news before 16:00 ET is assigned to that day. News at or after 16:00 ET, on weekends or on listed holidays is assigned to the next trading day. The holiday table covers 2024–2026. The cutoff remains 16:00 ET on early-close days.
- A row with no valid timestamp but a search date is assigned to the next trading day after that date. A search date does not establish the publication time.

For timestamped news, the daily interval includes the previous cutoff and excludes the current cutoff. This interval includes intraday news published after the close-to-close return period began. The current specification therefore measures a contemporaneous association. A forecast made at the previous close would need to exclude information released after that close.
