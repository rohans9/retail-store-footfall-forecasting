"""
Phase 2a – Preprocessing
=========================
* Absolute-value fix for negative net_sales / net_orders
* Gap classification (short / medium / structural)
* Imputation with ``is_imputed`` flag
* Structural-break splitting
* Minimum-history filtering
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.ingestion.loader import load_config

logger = logging.getLogger(__name__)


# ── helpers ──────────────────────────────────────────────────────────

def _consecutive_groups(mask: pd.Series) -> list[tuple[int, int]]:
    """Return list of (start_idx, length) for consecutive True runs."""
    groups = []
    start = None
    count = 0
    for i, val in enumerate(mask.values):
        if val:
            if start is None:
                start = i
            count += 1
        else:
            if start is not None:
                groups.append((start, count))
            start = None
            count = 0
    if start is not None:
        groups.append((start, count))
    return groups


# ── 1. Abs-value fix ────────────────────────────────────────────────

def fix_negative_values(df: pd.DataFrame) -> pd.DataFrame:
    """Convert negative net_sales and net_orders to absolute values."""
    for col in ("net_sales", "net_orders"):
        if col in df.columns:
            n_neg = (df[col] < 0).sum()
            if n_neg > 0:
                df[col] = df[col].abs()
                logger.info("Fixed %d negative values in '%s'.", n_neg, col)
    return df


# ── 2. Expand to full calendar per store ─────────────────────────────

def expand_calendar(
    df: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """
    For every store, ensure every date within [first_date, last_date] has a row.
    New rows will have NaN for numeric columns and ``is_imputed = False`` initially.
    """
    sid = config["data"]["store_id_column"]
    dcol = config["data"]["date_column"]

    all_dates = pd.date_range(df[dcol].min(), df[dcol].max(), freq="D")

    frames = []
    for store, grp in df.groupby(sid):
        min_d, max_d = grp[dcol].min(), grp[dcol].max()
        store_dates = pd.date_range(min_d, max_d, freq="D")
        idx = pd.DataFrame({dcol: store_dates})
        idx[sid] = store
        merged = idx.merge(grp, on=[sid, dcol], how="left")
        # carry forward store_name (static)
        sname = grp["store_name"].iloc[0]
        merged["store_name"] = sname
        frames.append(merged)

    expanded = pd.concat(frames, ignore_index=True)
    expanded["is_imputed"] = False
    logger.info(
        "Calendar expansion: %s → %s rows.",
        f"{len(df):,}",
        f"{len(expanded):,}",
    )
    return expanded


# ── 3. Gap classification & imputation ──────────────────────────────

def classify_and_impute_gaps(
    df: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """
    Per-store gap handling on the *target* column:
      - Short (1–3 days) → forward-fill
      - Medium (4–14 days) → fill with 0
      - Structural (>14 days) → split into separate sequences (segment_id)

    All imputed rows get ``is_imputed = True``.
    """
    sid = config["data"]["store_id_column"]
    dcol = config["data"]["date_column"]
    target = config["data"]["target_column"]
    short_max = config["imputation"]["short_gap_max"]
    medium_max = config["imputation"]["medium_gap_max"]

    df = df.sort_values([sid, dcol]).reset_index(drop=True)
    df["segment_id"] = 0  # default segment

    store_frames = []
    for store, grp in df.groupby(sid):
        grp = grp.sort_values(dcol).reset_index(drop=True)
        missing_mask = grp[target].isna()
        gap_groups = _consecutive_groups(missing_mask)

        segment_id = 0
        seg_col = np.zeros(len(grp), dtype=int)

        # Mark structural breaks first, then we'll handle imputation
        structural_starts: set[int] = set()
        for start_idx, length in gap_groups:
            if length > medium_max:
                # Mark as structural break – set segment boundary after gap
                structural_starts.add(start_idx)

        # Assign segment IDs
        in_structural = False
        for i in range(len(grp)):
            if i in structural_starts:
                in_structural = True
            if in_structural and not missing_mask.iloc[i]:
                segment_id += 1
                in_structural = False
            seg_col[i] = segment_id

        grp["segment_id"] = seg_col

        # Now impute non-structural gaps
        for start_idx, length in gap_groups:
            if length > medium_max:
                # Structural break – do NOT impute; leave as NaN
                continue
            elif length <= short_max:
                # Forward-fill
                for j in range(start_idx, start_idx + length):
                    if start_idx > 0:
                        grp.loc[grp.index[j], target] = grp.loc[grp.index[start_idx - 1], target]
                        grp.loc[grp.index[j], "is_imputed"] = True
                    # Also forward-fill other numeric columns
                    for col in ("net_sales", "net_orders", "net_atv", "qms_entries"):
                        if col in grp.columns and pd.isna(grp.loc[grp.index[j], col]):
                            if start_idx > 0:
                                grp.loc[grp.index[j], col] = grp.loc[grp.index[start_idx - 1], col]
            else:
                # Medium gap (4–14 days) → fill with 0
                for j in range(start_idx, start_idx + length):
                    grp.loc[grp.index[j], target] = 0
                    grp.loc[grp.index[j], "is_imputed"] = True
                    for col in ("net_sales", "net_orders", "net_atv", "qms_entries"):
                        if col in grp.columns and pd.isna(grp.loc[grp.index[j], col]):
                            grp.loc[grp.index[j], col] = 0

        store_frames.append(grp)

    result = pd.concat(store_frames, ignore_index=True)

    n_imputed = result["is_imputed"].sum()
    n_structural = result[target].isna().sum()
    logger.info(
        "Imputation complete: %d values imputed, %d structural-break NaNs remain.",
        n_imputed,
        n_structural,
    )
    return result


# ── 4. Drop structural-break NaN rows ───────────────────────────────

def drop_structural_nans(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Remove rows that are inside structural-break gaps (target still NaN)."""
    target = config["data"]["target_column"]
    before = len(df)
    df = df.dropna(subset=[target]).reset_index(drop=True)
    logger.info("Dropped %d structural-break NaN rows.", before - len(df))
    return df


# ── 5. Minimum-history filter ───────────────────────────────────────

def filter_min_history(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Remove stores with fewer than ``min_history_days`` rows."""
    sid = config["data"]["store_id_column"]
    min_days = config["data"]["min_history_days"]

    counts = df.groupby(sid).size()
    valid = counts[counts >= min_days].index
    before = df[sid].nunique()
    df = df[df[sid].isin(valid)].reset_index(drop=True)
    logger.info(
        "Min-history filter (%d days): %d → %d stores.",
        min_days,
        before,
        df[sid].nunique(),
    )
    return df


# ── Master preprocessor ─────────────────────────────────────────────

def run_preprocessing(
    df: pd.DataFrame,
    config: Optional[dict] = None,
) -> pd.DataFrame:
    """Execute the full preprocessing pipeline."""
    if config is None:
        config = load_config()

    logger.info("=" * 60)
    logger.info("PHASE 2a – Preprocessing")
    logger.info("=" * 60)

    df = fix_negative_values(df)
    df = expand_calendar(df, config)
    df = classify_and_impute_gaps(df, config)
    df = drop_structural_nans(df, config)
    df = filter_min_history(df, config)

    return df
