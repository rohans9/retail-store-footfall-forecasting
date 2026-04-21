"""
Phase 4a – Evaluation metrics
==============================
MAE, RMSE, MAPE, sMAPE, quantile loss, and prediction-interval (PI) coverage.
Segmented by store, region, and history-length bucket.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path("outputs/evaluation")


def _ensure_dir(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── Point metrics ────────────────────────────────────────────────────

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1.0) -> float:
    """MAPE with floor to avoid division by zero."""
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1.0) -> float:
    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), eps)
    return float(np.mean(2 * np.abs(y_true - y_pred) / denom) * 100)


# ── Quantile loss ────────────────────────────────────────────────────

def quantile_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Pinball loss for a single quantile."""
    e = y_true - y_pred
    return float(np.mean(np.maximum(q * e, (q - 1) * e)))


# ── Prediction interval coverage ────────────────────────────────────

def pi_coverage(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> float:
    """Fraction of observations within [lower, upper]."""
    inside = (y_true >= lower) & (y_true <= upper)
    return float(np.mean(inside))


def pi_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(upper - lower))


# ── Comprehensive report ─────────────────────────────────────────────

def compute_all_metrics(
    y_true: np.ndarray,
    y_pred_p50: np.ndarray,
    y_pred_p10: np.ndarray,
    y_pred_p90: np.ndarray,
) -> dict:
    """Return a dict of all metrics."""
    return {
        "MAE": mae(y_true, y_pred_p50),
        "RMSE": rmse(y_true, y_pred_p50),
        "MAPE": mape(y_true, y_pred_p50),
        "sMAPE": smape(y_true, y_pred_p50),
        "QL_10": quantile_loss(y_true, y_pred_p10, 0.1),
        "QL_50": quantile_loss(y_true, y_pred_p50, 0.5),
        "QL_90": quantile_loss(y_true, y_pred_p90, 0.9),
        "PI_coverage_80": pi_coverage(y_true, y_pred_p10, y_pred_p90),
        "PI_width_80": pi_width(y_pred_p10, y_pred_p90),
    }


# ── Segmented evaluation ────────────────────────────────────────────

def segmented_evaluation(
    results_df: pd.DataFrame,
    segment_col: str,
    y_true_col: str = "actual",
    y_p50_col: str = "pred_p50",
    y_p10_col: str = "pred_p10",
    y_p90_col: str = "pred_p90",
    save: bool = True,
) -> pd.DataFrame:
    """
    Compute metrics segmented by a categorical column (e.g. store, region,
    history_bucket).

    Expects ``results_df`` to have columns: actual, pred_p50, pred_p10, pred_p90,
    plus the segment column.
    """
    records = []
    for seg, grp in results_df.groupby(segment_col):
        m = compute_all_metrics(
            grp[y_true_col].values,
            grp[y_p50_col].values,
            grp[y_p10_col].values,
            grp[y_p90_col].values,
        )
        m[segment_col] = seg
        m["n_obs"] = len(grp)
        records.append(m)

    seg_df = pd.DataFrame(records)
    if save:
        out = _ensure_dir(OUTPUT_DIR)
        seg_df.to_csv(out / f"metrics_by_{segment_col}.csv", index=False)
        logger.info("Segmented metrics saved → %s", out / f"metrics_by_{segment_col}.csv")
    return seg_df


def history_length_buckets(df: pd.DataFrame, sid_col: str, date_col: str) -> pd.Series:
    """Assign each store to a history-length bucket."""
    counts = df.groupby(sid_col)[date_col].nunique()
    bins = [0, 30, 90, 180, 270, 366]
    labels = ["<30d", "30-90d", "90-180d", "180-270d", "270d+"]
    buckets = pd.cut(counts, bins=bins, labels=labels, right=True)
    return buckets.rename("history_bucket")
