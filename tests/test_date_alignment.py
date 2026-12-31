"""Tests for US equity trading-day time alignment without look-ahead bias."""

from datetime import date

import pandas as pd

from finbert_analysis.market_analysis import (
    align_news_to_trading_days,
    map_news_timestamp_to_target_trading_day,
)


def test_pre_market_weekday_maps_to_same_day():
    # Tuesday 2025-11-18 08:30 ET (pre-market) -> same trading day 2025-11-18
    ts = pd.Timestamp("2025-11-18 08:30:00", tz="America/New_York")
    assert map_news_timestamp_to_target_trading_day(ts) == date(2025, 11, 18)


def test_after_hours_weekday_maps_to_next_trading_day():
    # Tuesday 2025-11-18 16:05 ET (after market close) -> Wednesday 2025-11-19
    ts = pd.Timestamp("2025-11-18 16:05:00", tz="America/New_York")
    assert map_news_timestamp_to_target_trading_day(ts) == date(2025, 11, 19)


def test_friday_after_hours_maps_to_monday():
    # Friday 2025-11-14 17:00 ET -> Monday 2025-11-17
    ts = pd.Timestamp("2025-11-14 17:00:00", tz="America/New_York")
    assert map_news_timestamp_to_target_trading_day(ts) == date(2025, 11, 17)


def test_weekend_news_maps_to_monday():
    sat = pd.Timestamp("2025-11-15 11:00:00", tz="America/New_York")
    sun = pd.Timestamp("2025-11-16 20:00:00", tz="America/New_York")
    assert map_news_timestamp_to_target_trading_day(sat) == date(2025, 11, 17)
    assert map_news_timestamp_to_target_trading_day(sun) == date(2025, 11, 17)


def test_us_market_holiday_thanksgiving_2025():
    # Wednesday 2025-11-26 17:00 ET (after close before Thanksgiving 2025-11-27) -> Friday 2025-11-28
    wed_after = pd.Timestamp("2025-11-26 17:00:00", tz="America/New_York")
    thu_holiday = pd.Timestamp("2025-11-27 10:00:00", tz="America/New_York")
    assert map_news_timestamp_to_target_trading_day(wed_after) == date(2025, 11, 28)
    assert map_news_timestamp_to_target_trading_day(thu_holiday) == date(2025, 11, 28)


def test_date_only_fallback_maps_conservatively_to_next_trading_day():
    df = pd.DataFrame({"search_date": ["2025-11-14", "2025-11-15", "2025-11-26"]})
    aligned = align_news_to_trading_days(df, timestamp_col="published_at", date_only_fallback_col="search_date")
    assert aligned["target_trading_day"].tolist() == [
        date(2025, 11, 17),
        date(2025, 11, 17),
        date(2025, 11, 28),
    ]


def test_batch_preserves_naive_eastern_time_and_explicit_offsets():
    news = pd.DataFrame({"published_at": ["2025-11-18 16:00", "2025-11-18T20:59:00Z"]})
    assert align_news_to_trading_days(news)["target_trading_day"].tolist() == [
        date(2025, 11, 19), date(2025, 11, 18)
    ]


def test_batch_uses_date_fallback_per_row():
    news = pd.DataFrame({
        "published_at": ["2025-11-18 08:00", None, "invalid", None],
        "search_date": ["2025-11-18", "2025-11-26", "2025-11-14", None],
    })
    assert align_news_to_trading_days(news)["target_trading_day"].tolist() == [
        date(2025, 11, 18), date(2025, 11, 28), date(2025, 11, 17)
    ]
