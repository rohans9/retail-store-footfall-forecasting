"""
Data ingestion & schema validation.
Reads raw CSV, validates schema, applies basic type coercions, and exposes a
clean DataFrame to downstream modules.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = {
    "id",
    "date",
    "store_code",
    "store_name",
    "net_sales",
    "net_atv",
    "net_orders",
    "footfall",
    "ff_conv_pct",
    "qms_entries",
    "remote_eye_tests",
    "eye_tests",
    "eye_test_to_ff",
    "et_conversion_pct",
}


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def validate_schema(df: pd.DataFrame) -> None:
    """Raise ValueError if required columns are missing."""
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in raw data: {missing}")
    logger.info("Schema validation passed – %d columns present.", len(df.columns))


def load_raw_data(
    path: Optional[str] = None,
    config: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Load raw CSV, validate schema, coerce types.

    Parameters
    ----------
    path : str, optional
        Explicit path to the CSV.  Falls back to config["data"]["raw_path"].
    config : dict, optional
        Parsed config.yaml.

    Returns
    -------
    pd.DataFrame with parsed dates and cleaned column names.
    """
    if config is None:
        config = load_config()

    csv_path = path or config["data"]["raw_path"]
    logger.info("Loading raw data from %s …", csv_path)
    df = pd.read_csv(csv_path)

    # Lowercase & strip column names for safety
    df.columns = df.columns.str.strip().str.lower()

    validate_schema(df)

    # Parse date
    date_col = config["data"]["date_column"]
    df[date_col] = pd.to_datetime(df[date_col], format=config["data"]["date_format"])

    # Basic info
    n_stores = df[config["data"]["store_id_column"]].nunique()
    date_min, date_max = df[date_col].min(), df[date_col].max()
    logger.info(
        "Loaded %s rows | %d stores | %s → %s",
        f"{len(df):,}",
        n_stores,
        date_min.date(),
        date_max.date(),
    )
    return df


def store_coverage_summary(df: pd.DataFrame, config: Optional[dict] = None) -> pd.DataFrame:
    """Per-store coverage report: first date, last date, n_days, pct_missing."""
    if config is None:
        config = load_config()

    sid = config["data"]["store_id_column"]
    dcol = config["data"]["date_column"]

    full_range = (df[dcol].max() - df[dcol].min()).days + 1

    summary = (
        df.groupby(sid)
        .agg(
            first_date=(dcol, "min"),
            last_date=(dcol, "max"),
            n_days=(dcol, "nunique"),
        )
        .assign(
            expected_days=lambda x: (x["last_date"] - x["first_date"]).dt.days + 1,
            pct_present=lambda x: x["n_days"] / x["expected_days"] * 100,
            pct_of_full_range=lambda x: x["n_days"] / full_range * 100,
        )
        .sort_values("n_days")
    )
    return summary
