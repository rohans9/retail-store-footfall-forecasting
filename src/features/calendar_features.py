"""
Calendar & holiday features for Indian retail.
"""

from __future__ import annotations

import logging
from typing import Optional

import holidays
import numpy as np
import pandas as pd

from src.ingestion.loader import load_config

logger = logging.getLogger(__name__)

# Indian public holidays via the ``holidays`` library
INDIA_HOLIDAYS = holidays.India(years=range(2025, 2027))


def add_calendar_features(df: pd.DataFrame, config: Optional[dict] = None) -> pd.DataFrame:
    """
    Add pure calendar features derived from the date column:
      - day_of_week (0=Mon … 6=Sun)
      - day_of_month
      - week_of_year
      - month
      - quarter
      - is_weekend
      - is_month_start / is_month_end
      - is_indian_holiday
      - holiday_name (categorical, empty string if none)
      - days_to_next_holiday / days_since_last_holiday
    """
    if config is None:
        config = load_config()

    dcol = config["data"]["date_column"]

    d = df[dcol]
    df["day_of_week"] = d.dt.dayofweek
    df["day_of_month"] = d.dt.day
    df["week_of_year"] = d.dt.isocalendar().week.astype(int)
    df["month"] = d.dt.month
    df["quarter"] = d.dt.quarter
    df["is_weekend"] = (d.dt.dayofweek >= 5).astype(int)
    df["is_month_start"] = d.dt.is_month_start.astype(int)
    df["is_month_end"] = d.dt.is_month_end.astype(int)

    # Indian holidays
    holiday_dates = set(INDIA_HOLIDAYS.keys())
    df["is_indian_holiday"] = d.dt.date.apply(lambda x: int(x in holiday_dates))
    df["holiday_name"] = d.dt.date.apply(lambda x: INDIA_HOLIDAYS.get(x, ""))

    # Distance to nearest holiday
    sorted_hols = sorted(holiday_dates)
    hol_arr = np.array([pd.Timestamp(h) for h in sorted_hols])

    def _dist(dt):
        ts = pd.Timestamp(dt)
        idx = np.searchsorted(hol_arr, ts)
        before = (ts - hol_arr[max(0, idx - 1)]).days if idx > 0 else 999
        after = (hol_arr[min(idx, len(hol_arr) - 1)] - ts).days if idx < len(hol_arr) else 999
        return before, max(0, after)

    dist = df[dcol].apply(lambda x: _dist(x))
    df["days_since_last_holiday"] = dist.apply(lambda x: x[0])
    df["days_to_next_holiday"] = dist.apply(lambda x: x[1])

    logger.info("Calendar features added: %d new columns.", 12)
    return df
