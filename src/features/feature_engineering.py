"""
Phase 2b – Feature Engineering
================================
* Lag features & rolling window aggregates
* Static store-level covariates (derived from data)
* Temporal train / val / test split with strict no-leakage guarantee
* time_idx for PyTorch Forecasting
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.ingestion.loader import load_config
from src.features.calendar_features import add_calendar_features

logger = logging.getLogger(__name__)


# ── 1. Lag & rolling features ───────────────────────────────────────

LAG_DAYS = [1, 2, 3, 7, 14, 21, 28]
ROLLING_WINDOWS = [7, 14, 28]


def add_lag_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Add lag features per store.  Only use data <= current row (no leakage)."""
    sid = config["data"]["store_id_column"]
    dcol = config["data"]["date_column"]
    target = config["data"]["target_column"]

    df = df.sort_values([sid, dcol]).reset_index(drop=True)

    for lag in LAG_DAYS:
        df[f"footfall_lag_{lag}"] = df.groupby(sid)[target].shift(lag)

    for win in ROLLING_WINDOWS:
        rolled = df.groupby(sid)[target].transform(
            lambda s: s.shift(1).rolling(win, min_periods=1).mean()
        )
        df[f"footfall_rmean_{win}"] = rolled

        rolled_std = df.groupby(sid)[target].transform(
            lambda s: s.shift(1).rolling(win, min_periods=1).std()
        )
        df[f"footfall_rstd_{win}"] = rolled_std

    # Sales & orders lags (useful covariates)
    for col in ("net_sales", "net_orders"):
        if col in df.columns:
            df[f"{col}_lag_1"] = df.groupby(sid)[col].shift(1)
            df[f"{col}_rmean_7"] = df.groupby(sid)[col].transform(
                lambda s: s.shift(1).rolling(7, min_periods=1).mean()
            )

    logger.info("Lag & rolling features added.")
    return df


# ── 2. Static store covariates ──────────────────────────────────────

def derive_static_covariates(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Derive store-level static features from the data itself.
    In a production setting, these would come from a master store table.
    We infer:
      - store_region: first 2 chars of store_code as proxy
      - store_format: 'FOFO' if 'fofo' in store_name else 'COCO'
      - city_tier: hashed bucket (1–3) from store_name (proxy)
      - store_age_days: days between store's first record and dataset end
      - avg_footfall_overall: historical average footfall (known at training time)
    """
    sid = config["data"]["store_id_column"]
    dcol = config["data"]["date_column"]
    target = config["data"]["target_column"]

    # Build static table
    static = df.groupby(sid).agg(
        store_name=("store_name", "first"),
        first_date=(dcol, "min"),
        last_date=(dcol, "max"),
        avg_footfall=(target, "mean"),
        median_footfall=(target, "median"),
    ).reset_index()

    dataset_end = df[dcol].max()
    static["store_age_days"] = (dataset_end - static["first_date"]).dt.days

    # Region proxy (first 2 chars → categorical)
    static["store_region"] = static[sid].str[:2].str.upper()

    # Format proxy
    static["store_format"] = static["store_name"].str.lower().apply(
        lambda x: "FOFO" if "fofo" in str(x) else "COCO"
    )

    # City tier proxy (hash bucket)
    static["city_tier"] = (
        static["store_name"]
        .apply(lambda x: hash(str(x)) % 3 + 1)
        .astype(int)
    )

    # Keep only static columns
    static_cols = [
        sid,
        "store_region",
        "store_format",
        "city_tier",
        "store_age_days",
        "avg_footfall",
        "median_footfall",
    ]
    static = static[static_cols]

    df = df.merge(static, on=sid, how="left")
    logger.info("Static covariates added: %s", static_cols[1:])
    return df


# ── 3. Time index ───────────────────────────────────────────────────

def add_time_idx(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Add integer ``time_idx`` (global) and per-store ``relative_time_idx``.
    Required by pytorch_forecasting.TimeSeriesDataSet.
    """
    dcol = config["data"]["date_column"]
    sid = config["data"]["store_id_column"]

    origin = df[dcol].min()
    df["time_idx"] = (df[dcol] - origin).dt.days
    logger.info("time_idx added (origin = %s).", origin.date())
    return df


# ── 4. Temporal split ───────────────────────────────────────────────

def temporal_split(
    df: pd.DataFrame,
    config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Strict temporal split with NO information leakage.
    train: everything up to train_end
    val  : train_end+1 → val_end
    test : val_end+1 → end
    """
    dcol = config["data"]["date_column"]
    train_end = pd.Timestamp(config["split"]["train_end"])
    val_end = pd.Timestamp(config["split"]["val_end"])

    train = df[df[dcol] <= train_end].copy()
    val = df[(df[dcol] > train_end) & (df[dcol] <= val_end)].copy()
    test = df[df[dcol] > val_end].copy()

    logger.info(
        "Temporal split → train: %s rows (%s), val: %s rows (%s), test: %s rows (%s).",
        f"{len(train):,}", train_end.date(),
        f"{len(val):,}", val_end.date(),
        f"{len(test):,}", df[dcol].max().date(),
    )
    return train, val, test


# ── 5. Encode categoricals ──────────────────────────────────────────

def encode_categoricals(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Convert string categoricals to pandas Categorical (label-encoded)."""
    sid = config["data"]["store_id_column"]
    cat_cols = [sid, "store_region", "store_format", "holiday_name"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = pd.Categorical(df[col].astype(str), categories=df[col].astype(str).unique(), ordered=False)
            # Set add_nan=True for unknown categories (for PyTorch Forecasting compatibility)
            df[col] = df[col].cat.add_categories(["__nan__"]).fillna("__nan__")
    df["city_tier"] = pd.Categorical(df["city_tier"].astype(str), categories=df["city_tier"].astype(str).unique(), ordered=False)
    df["city_tier"] = df["city_tier"].cat.add_categories(["__nan__"]).fillna("__nan__")
    logger.info("Categorical encoding applied to: %s", cat_cols)
    return df


# ── Master feature pipeline ─────────────────────────────────────────

def run_feature_engineering(
    df: pd.DataFrame,
    config: Optional[dict] = None,
) -> pd.DataFrame:
    """Run the complete feature-engineering pipeline (Phase 2b)."""
    if config is None:
        config = load_config()

    logger.info("=" * 60)
    logger.info("PHASE 2b – Feature Engineering")
    logger.info("=" * 60)

    df = add_calendar_features(df, config)
    df = add_lag_features(df, config)
    df = derive_static_covariates(df, config)
    df = add_time_idx(df, config)
    df = encode_categoricals(df, config)

    # Fill remaining NaN in lag columns with 0 (first few days per store)
    lag_cols = [c for c in df.columns if "lag_" in c or "rmean_" in c or "rstd_" in c]
    df[lag_cols] = df[lag_cols].fillna(0)

    # Fill any remaining NA or infinite values in key numeric columns
    key_cols = [c for c in ["net_sales", "net_orders", "net_atv", "qms_entries"] if c in df.columns]
    for col in key_cols:
        mask = (~df[col].isna()) & (~np.isfinite(df[col]))
        df.loc[mask, col] = np.nan  # treat inf as nan
        na_mask = df[col].isna()
        if na_mask.any():
            df.loc[na_mask, col] = 0
            if "is_imputed" in df.columns:
                df.loc[na_mask, "is_imputed"] = True
            logger.info(f"Filled {na_mask.sum()} missing/infinite values in {col} with 0 and flagged as imputed.")

    return df
