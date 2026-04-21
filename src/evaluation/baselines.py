"""
Phase 4b – Baseline models
============================
Naïve (seasonal & last-value), SARIMA, and LightGBM baselines.
"""

from __future__ import annotations

import logging
import warnings
from typing import Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.ingestion.loader import load_config

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)


# ── 1. Naïve baselines ──────────────────────────────────────────────

def naive_last_value(train_series: pd.Series, horizon: int) -> np.ndarray:
    """Forecast = last observed value, repeated ``horizon`` times."""
    return np.full(horizon, train_series.iloc[-1])


def naive_seasonal(train_series: pd.Series, horizon: int, period: int = 7) -> np.ndarray:
    """Repeat last ``period`` days cyclically."""
    tail = train_series.values[-period:]
    reps = int(np.ceil(horizon / period))
    return np.tile(tail, reps)[:horizon]


# ── 2. SARIMA ────────────────────────────────────────────────────────

def sarima_forecast(
    train_series: pd.Series,
    horizon: int,
    order: tuple = (1, 1, 1),
    seasonal_order: tuple = (1, 1, 1, 7),
) -> np.ndarray:
    """Fit SARIMA on a single store's training data and forecast ``horizon`` steps."""
    try:
        model = SARIMAX(
            train_series,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fit = model.fit(disp=False, maxiter=200)
        fc = fit.forecast(horizon)
        return np.maximum(fc.values, 0)  # footfall ≥ 0
    except Exception as e:
        logger.warning("SARIMA failed: %s → falling back to naïve.", e)
        return naive_seasonal(train_series, horizon)


# ── 3. LightGBM ─────────────────────────────────────────────────────

LGBM_FEATURES = [
    "day_of_week",
    "day_of_month",
    "week_of_year",
    "month",
    "is_weekend",
    "is_indian_holiday",
    "footfall_lag_1",
    "footfall_lag_7",
    "footfall_lag_14",
    "footfall_lag_28",
    "footfall_rmean_7",
    "footfall_rmean_14",
    "footfall_rmean_28",
    "footfall_rstd_7",
    "net_sales_lag_1",
    "net_sales_rmean_7",
    "net_orders_lag_1",
    "net_orders_rmean_7",
    "store_age_days",
    "avg_footfall",
]


def train_lightgbm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: Optional[dict] = None,
) -> lgb.LGBMRegressor:
    """
    Train a global LightGBM model (same structure as TFT – one model, all stores).
    """
    if config is None:
        config = load_config()

    target = config["data"]["target_column"]
    params = config["baselines"]["lgbm_params"]

    feats = [f for f in LGBM_FEATURES if f in train_df.columns]

    model = lgb.LGBMRegressor(**params, random_state=config["seed"], verbose=-1)
    model.fit(
        train_df[feats],
        train_df[target],
        eval_set=[(val_df[feats], val_df[target])],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    logger.info("LightGBM trained – best iteration %d.", model.best_iteration_)
    return model


def predict_lightgbm(model: lgb.LGBMRegressor, df: pd.DataFrame) -> np.ndarray:
    feats = [f for f in LGBM_FEATURES if f in df.columns]
    preds = model.predict(df[feats])
    return np.maximum(preds, 0)


# ── 4. Run all baselines ────────────────────────────────────────────

def run_baselines(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Run naïve + SARIMA (per-store samples) + LightGBM baselines on the
    test set.  Returns a DataFrame of predictions for comparison.
    """
    if config is None:
        config = load_config()

    sid = config["data"]["store_id_column"]
    dcol = config["data"]["date_column"]
    target = config["data"]["target_column"]

    # --- LightGBM (global) ---
    lgbm_model = train_lightgbm(train_df, val_df, config)
    test_df = test_df.copy()
    test_df["lgbm_pred"] = predict_lightgbm(lgbm_model, test_df)

    # --- Naïve & SARIMA (per-store) ---
    naive_preds = []
    sarima_preds = []
    horizon = config["model"]["max_prediction_length"]

    stores = test_df[sid].unique()
    sarima_sample = np.random.RandomState(42).choice(
        stores, min(50, len(stores)), replace=False
    )

    for store in stores:
        ts_train = train_df[train_df[sid] == store].sort_values(dcol)[target]
        ts_test = test_df[test_df[sid] == store].sort_values(dcol)
        n = len(ts_test)

        if len(ts_train) < 14:
            naive_preds.extend([0] * n)
            sarima_preds.extend([0] * n)
            continue

        nf = naive_seasonal(ts_train, n)
        naive_preds.extend(nf.tolist())

        if store in sarima_sample:
            sf = sarima_forecast(
                ts_train.iloc[-180:],  # limit to recent 6 months for speed
                n,
                order=tuple(config["baselines"]["sarima_order"]),
                seasonal_order=tuple(config["baselines"]["sarima_seasonal_order"]),
            )
            sarima_preds.extend(sf.tolist())
        else:
            sarima_preds.extend(nf.tolist())  # fallback

    test_df["naive_pred"] = naive_preds
    test_df["sarima_pred"] = sarima_preds

    logger.info("Baselines computed: naïve, SARIMA (sampled %d stores), LightGBM.", len(sarima_sample))
    return test_df
