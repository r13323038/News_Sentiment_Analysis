"""Time alignment, daily sentiment aggregation, and exploratory market analysis."""

from __future__ import annotations

from datetime import date, time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import accuracy_score

US_EASTERN = ZoneInfo("America/New_York")

# Observed US equity market holidays (NYSE/NASDAQ) for 2024-2026
US_MARKET_HOLIDAYS: set[date] = {
    # 2024
    date(2024, 1, 1),
    date(2024, 1, 15),
    date(2024, 2, 19),
    date(2024, 3, 29),
    date(2024, 5, 27),
    date(2024, 6, 19),
    date(2024, 7, 4),
    date(2024, 9, 2),
    date(2024, 11, 28),
    date(2024, 12, 25),
    # 2025
    date(2025, 1, 1),
    date(2025, 1, 9),   # National Day of Mourning (Jimmy Carter)
    date(2025, 1, 20),
    date(2025, 2, 17),
    date(2025, 4, 18),
    date(2025, 5, 26),
    date(2025, 6, 19),
    date(2025, 7, 4),
    date(2025, 9, 1),
    date(2025, 11, 27),
    date(2025, 12, 25),
    # 2026
    date(2026, 1, 1),
    date(2026, 1, 19),
    date(2026, 2, 16),
    date(2026, 4, 3),
    date(2026, 5, 25),
    date(2026, 6, 19),
    date(2026, 7, 3),
    date(2026, 9, 7),
    date(2026, 11, 26),
    date(2026, 12, 25),
}


def is_us_trading_day(d: date, holidays: set[date] | None = None) -> bool:
    """Return True if date `d` is a weekday and not a US equity market holiday."""
    holiday_set = holidays if holidays is not None else US_MARKET_HOLIDAYS
    return d.weekday() < 5 and d not in holiday_set


def next_us_trading_day(d: date, holidays: set[date] | None = None) -> date:
    """Return the first US equity trading day strictly after `d`."""
    candidate = d + pd.Timedelta(days=1)
    while not is_us_trading_day(candidate, holidays=holidays):
        candidate = candidate + pd.Timedelta(days=1)
    return candidate


def map_news_timestamp_to_target_trading_day(
    timestamp: pd.Timestamp,
    market_close: time = time(16, 0),
    holidays: set[date] | None = None,
) -> date:
    """Map a news publication timestamp to the first affected US trading day.

    Descriptive alignment (fixed close, no early-close adjustment):
    - News published on a trading day *before* market close (16:00 ET) can be
      reflected in that same trading day's close-to-close return.
    - News published *at or after* market close (16:00 ET) on a trading day, or on
      any weekend/holiday, can only affect the *next* US trading day.

    Note: If the input timestamp is timezone-naive, it is assumed to be in US Eastern Time.
    """
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is None:
        ts_et = ts.tz_localize(US_EASTERN)
    else:
        ts_et = ts.tz_convert(US_EASTERN)

    pub_date = ts_et.date()
    pub_time = ts_et.time()

    if is_us_trading_day(pub_date, holidays=holidays) and pub_time < market_close:
        return pub_date
    return next_us_trading_day(pub_date, holidays=holidays)


def align_news_to_trading_days(
    df_news: pd.DataFrame,
    timestamp_col: str = "published_at",
    date_only_fallback_col: str | None = "search_date",
    holidays: set[date] | None = None,
) -> pd.DataFrame:
    """Attach `target_trading_day` to each news row without double-lagging.

    If `timestamp_col` is present and non-null, uses exact ET market-close alignment.
    If only a date column (`date_only_fallback_col`) is available (no publication time),
    conservatively maps the entire calendar day to the *next* US trading day to avoid
    look-ahead bias from after-hours articles.
    """
    out = df_news.copy()
    if timestamp_col not in out and not (date_only_fallback_col and date_only_fallback_col in out):
        raise ValueError(
            f"Neither {timestamp_col!r} nor {date_only_fallback_col!r} found in news DataFrame."
        )

    # Parse individually so naive ET timestamps and explicit offsets can coexist.
    missing = pd.Series(pd.NaT, index=out.index)
    timestamps = out.get(timestamp_col, missing)
    dates = out.get(date_only_fallback_col, missing) if date_only_fallback_col else missing
    targets = []
    for raw, fallback in zip(timestamps, dates):
        ts = pd.to_datetime(raw, errors="coerce")
        if pd.notna(ts):
            targets.append(map_news_timestamp_to_target_trading_day(ts, holidays=holidays))
        else:
            day = pd.to_datetime(fallback, errors="coerce")
            targets.append(next_us_trading_day(day.date(), holidays=holidays) if pd.notna(day) else None)
    out["target_trading_day"] = targets
    return out.dropna(subset=["target_trading_day"]).reset_index(drop=True)


def aggregate_daily_sentiment(
    df_aligned: pd.DataFrame,
    trading_day_col: str = "target_trading_day",
    score_col: str = "sentiment_score",
    label_col: str = "predicted_label",
) -> pd.DataFrame:
    """Aggregate headline-level sentiment into trading-day features."""
    work = df_aligned.copy()
    work["is_positive"] = (work[label_col].astype(str).str.lower() == "positive").astype(int)
    work["is_negative"] = (work[label_col].astype(str).str.lower() == "negative").astype(int)

    agg = work.groupby(trading_day_col).agg(
        avg_sentiment=(score_col, "mean"),
        std_sentiment=(score_col, "std"),
        news_volume=(score_col, "count"),
        count_positive=("is_positive", "sum"),
        count_negative=("is_negative", "sum"),
    )
    agg["std_sentiment"] = agg["std_sentiment"].fillna(0.0)
    denom = agg["count_positive"] + agg["count_negative"]
    agg["bullish_ratio"] = np.where(denom > 0, agg["count_positive"] / denom, 0.5)
    agg.index = pd.to_datetime(agg.index)
    agg.index.name = "trade_date"
    return agg.sort_index()


def compute_market_returns(
    prices: pd.Series,
    return_type: str = "log",
) -> pd.DataFrame:
    """Compute consistent daily returns, lagged returns, and directional target."""
    s = prices.sort_index().astype(float)
    if return_type == "log":
        ret = np.log(s / s.shift(1)) * 100.0
    elif return_type == "simple":
        ret = (s / s.shift(1) - 1.0) * 100.0
    else:
        raise ValueError(f"Unsupported return_type: {return_type!r}. Use 'log' or 'simple'.")

    df = pd.DataFrame(
        {
            "close": s,
            "return_pct": ret,
            "lag_return_pct": ret.shift(1),
            "target_up": (ret > 0).astype(int),
        }
    )
    return df.dropna()


def fit_exploratory_dynamic_logit(
    df_market: pd.DataFrame,
    df_daily_sentiment: pd.DataFrame,
    feature_cols: tuple[str, ...] = ("avg_sentiment", "std_sentiment", "lag_return_pct"),
) -> dict[str, Any]:
    """Fit an exploratory in-sample Dynamic Logistic Regression model.

    Note: Because `df_daily_sentiment` is already aligned to `target_trading_day`
    (using only information available prior to that trading day's close), no
    additional `.shift(1)` is applied here, avoiding the double-lag bug.
    """
    merged = pd.merge(
        df_market[["target_up", "lag_return_pct", "return_pct"]],
        df_daily_sentiment[["avg_sentiment", "std_sentiment", "bullish_ratio", "news_volume"]],
        left_index=True,
        right_index=True,
        how="inner",
    ).dropna()

    n_obs = len(merged)
    if n_obs < 10:
        raise ValueError(f"Insufficient overlapping observations for Logit regression (N={n_obs}).")

    X = sm.add_constant(merged[list(feature_cols)], has_constant="add")
    y = merged["target_up"]
    model = sm.Logit(y, X).fit(disp=False)

    probs = model.predict(X)
    preds = (probs > 0.5).astype(int)
    in_sample_acc = float(accuracy_score(y, preds))
    majority_baseline = float(max(y.mean(), 1.0 - y.mean()))

    return {
        "n_obs": n_obs,
        "evaluation_type": "in_sample_exploratory",
        "in_sample_accuracy": round(in_sample_acc, 4),
        "majority_baseline": round(majority_baseline, 4),
        "pseudo_r2": round(float(model.prsquared), 4),
        "coefficients": {k: round(float(v), 4) for k, v in model.params.items()},
        "p_values": {k: round(float(v), 4) for k, v in model.pvalues.items()},
    }
