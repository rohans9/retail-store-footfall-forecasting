"""
Data drift monitoring hooks.
Computes simple statistical drift indicators on incoming data
and logs them. Designed to be called periodically or on each
prediction batch.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

logger = logging.getLogger(__name__)


def compute_drift(
    reference: pd.Series,
    current: pd.Series,
    column_name: str = "feature",
) -> dict:
    """
    Compare reference and current distributions.
    Returns KS statistic, p-value, Wasserstein distance, and mean shift.
    """
    ref = reference.dropna().values.astype(float)
    cur = current.dropna().values.astype(float)

    ks_stat, ks_pval = ks_2samp(ref, cur)
    w_dist = wasserstein_distance(ref, cur)
    mean_shift = float(np.mean(cur) - np.mean(ref))
    std_ratio = float(np.std(cur) / max(np.std(ref), 1e-8))

    result = {
        "column": column_name,
        "ks_statistic": round(ks_stat, 4),
        "ks_pvalue": round(ks_pval, 6),
        "wasserstein_distance": round(w_dist, 4),
        "mean_shift": round(mean_shift, 4),
        "std_ratio": round(std_ratio, 4),
        "drift_detected": ks_pval < 0.01,
    }
    return result


def monitor_batch(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Run drift checks across multiple columns.
    Returns a summary DataFrame.
    """
    if columns is None:
        columns = ["footfall", "net_sales", "net_orders"]

    records = []
    for col in columns:
        if col in reference_df.columns and col in current_df.columns:
            rec = compute_drift(reference_df[col], current_df[col], col)
            records.append(rec)

    drift_df = pd.DataFrame(records)
    drifted = drift_df[drift_df["drift_detected"]]
    if not drifted.empty:
        logger.warning(
            "DATA DRIFT detected in %d columns: %s",
            len(drifted),
            drifted["column"].tolist(),
        )
    else:
        logger.info("No significant data drift detected.")

    return drift_df
