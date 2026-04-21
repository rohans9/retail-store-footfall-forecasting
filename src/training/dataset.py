"""
Phase 3a – Dataset construction for PyTorch Forecasting TFT.
=============================================================
Builds TimeSeriesDataSet objects for train / val / test with
correct variable roles (past-known, future-known, static-cat,
static-real, time-varying-unknown).
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data.encoders import NaNLabelEncoder

from src.ingestion.loader import load_config

logger = logging.getLogger(__name__)

# ── Variable role definitions ────────────────────────────────────────

# Time-varying KNOWN reals (available in the future)
FUTURE_KNOWN_REALS = [
    "day_of_week",
    "day_of_month",
    "week_of_year",
    "month",
    "quarter",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "is_indian_holiday",
    "days_since_last_holiday",
    "days_to_next_holiday",
]

# Time-varying UNKNOWN reals (only known up to present)
PAST_OBSERVED_REALS = [
    "net_sales",
    "net_orders",
    "net_atv",
    "qms_entries",
    "footfall_lag_1",
    "footfall_lag_7",
    "footfall_lag_14",
    "footfall_lag_28",
    "footfall_rmean_7",
    "footfall_rmean_14",
    "footfall_rmean_28",
    "footfall_rstd_7",
    "footfall_rstd_14",
    "footfall_rstd_28",
    "net_sales_lag_1",
    "net_sales_rmean_7",
    "net_orders_lag_1",
    "net_orders_rmean_7",
    "is_imputed",
]

# Static categoricals
STATIC_CATEGORICALS = [
    "store_code",
    "store_region",
    "store_format",
    "city_tier",
]

# Static reals
STATIC_REALS = [
    "store_age_days",
    "avg_footfall",
    "median_footfall",
]

# Time-varying known categoricals
FUTURE_KNOWN_CATEGORICALS = [
    "holiday_name",
]


def build_training_dataset(
    train_df: pd.DataFrame,
    config: Optional[dict] = None,
) -> TimeSeriesDataSet:
    """
    Build the training TimeSeriesDataSet.

    Parameters
    ----------
    train_df : pd.DataFrame
        Pre-processed training slice (already feature-engineered).
    config : dict, optional

    Returns
    -------
    pytorch_forecasting.TimeSeriesDataSet
    """
    if config is None:
        config = load_config()

    mcfg = config["model"]
    sid = config["data"]["store_id_column"]
    target = config["data"]["target_column"]

    # Ensure is_imputed is float for TFT
    if "is_imputed" in train_df.columns:
        train_df["is_imputed"] = train_df["is_imputed"].astype(float)

    # Filter variable lists to those actually present
    _future_reals = [c for c in FUTURE_KNOWN_REALS if c in train_df.columns]
    _past_reals = [c for c in PAST_OBSERVED_REALS if c in train_df.columns]
    _static_cats = [c for c in STATIC_CATEGORICALS if c in train_df.columns]
    _static_reals = [c for c in STATIC_REALS if c in train_df.columns]
    _future_cats = [c for c in FUTURE_KNOWN_CATEGORICALS if c in train_df.columns]

    # Use NaNLabelEncoder(add_nan=True) so unknown categories in val/test don't raise KeyError
    categorical_encoders = {
        cat: NaNLabelEncoder(add_nan=True) for cat in _static_cats + _future_cats
    }

    dataset = TimeSeriesDataSet(
        train_df,
        time_idx="time_idx",
        target=target,
        group_ids=[sid],
        max_encoder_length=mcfg["max_encoder_length"],
        max_prediction_length=mcfg["max_prediction_length"],
        static_categoricals=_static_cats,
        static_reals=_static_reals,
        time_varying_known_categoricals=_future_cats,
        time_varying_known_reals=_future_reals,
        time_varying_unknown_reals=_past_reals + [target],
        target_normalizer=GroupNormalizer(
            groups=[sid],
            transformation="softplus",
        ),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
        categorical_encoders=categorical_encoders,
    )

    logger.info(
        "Training dataset built: %d samples, encoder=%d, decoder=%d.",
        len(dataset),
        mcfg["max_encoder_length"],
        mcfg["max_prediction_length"],
    )
    return dataset


def build_val_dataset(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    training_dataset: TimeSeriesDataSet,
) -> TimeSeriesDataSet:
    """
    Build validation dataset.
    Pass train+val so stores have full encoder history available.
    min_prediction_idx restricts predictions to val period only.
    """
    for df in (train_df, val_df):
        if "is_imputed" in df.columns:
            df["is_imputed"] = df["is_imputed"].astype(float)
    combined = pd.concat([train_df, val_df], ignore_index=True)
    min_pred_idx = int(val_df["time_idx"].min())
    val_ds = TimeSeriesDataSet.from_dataset(
        training_dataset,
        combined,
        predict=False,
        stop_randomization=True,
        min_prediction_idx=min_pred_idx,
    )
    logger.info("Validation dataset built: %d samples.", len(val_ds))
    return val_ds


def build_test_dataset(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    training_dataset: TimeSeriesDataSet,
) -> TimeSeriesDataSet:
    """
    Build test dataset.
    Pass train+val+test so stores have full encoder history available.
    min_prediction_idx restricts predictions to test period only.
    """
    for df in (train_df, val_df, test_df):
        if "is_imputed" in df.columns:
            df["is_imputed"] = df["is_imputed"].astype(float)
    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    min_pred_idx = int(test_df["time_idx"].min())
    test_ds = TimeSeriesDataSet.from_dataset(
        training_dataset,
        combined,
        predict=True,
        stop_randomization=True,
        min_prediction_idx=min_pred_idx,
    )
    logger.info("Test dataset built: %d samples.", len(test_ds))
    return test_ds


def _build_test_dataset_legacy(
    test_df: pd.DataFrame,
    training_dataset: TimeSeriesDataSet,
) -> TimeSeriesDataSet:
    """Legacy stub – kept for backward compat only. Prefer build_test_dataset."""
    if "is_imputed" in test_df.columns:
        test_df["is_imputed"] = test_df["is_imputed"].astype(float)
    test_ds = TimeSeriesDataSet.from_dataset(
        training_dataset, test_df, predict=True, stop_randomization=True
    )
    logger.info("Test dataset built: %d samples.", len(test_ds))
    return test_ds
