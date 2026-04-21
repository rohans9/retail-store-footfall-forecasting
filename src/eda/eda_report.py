"""
Phase 1 – Exploratory Data Analysis
=====================================
* Schema validation (delegated to loader)
* Per-store completeness audit & coverage mapping
* Distribution analysis of target and numeric columns
* Autocorrelation checks on footfall
* Outlier flagging (IQR + Z-score)

All heavy plots are saved to  ``outputs/eda/`` as PNG and interactive HTML.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.tsa.stattools import acf, pacf

from src.ingestion.loader import load_config, load_raw_data, store_coverage_summary

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=FutureWarning)

OUTPUT_DIR = Path("outputs/eda")


def _ensure_dir(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── 1. Schema & shape report ────────────────────────────────────────
def schema_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return column-level dtype / null / unique counts."""
    report = pd.DataFrame(
        {
            "dtype": df.dtypes,
            "non_null": df.notnull().sum(),
            "null_count": df.isnull().sum(),
            "null_pct": (df.isnull().sum() / len(df) * 100).round(2),
            "n_unique": df.nunique(),
        }
    )
    return report


# ── 2. Per-store completeness audit ─────────────────────────────────
def completeness_audit(
    df: pd.DataFrame, config: dict, save: bool = True
) -> pd.DataFrame:
    """
    Builds a per-store completeness table and optionally saves a
    heatmap of daily presence across stores (sampled for readability).
    """
    summary = store_coverage_summary(df, config)

    if save:
        out = _ensure_dir(OUTPUT_DIR)
        summary.to_csv(out / "store_completeness.csv")
        logger.info("Store completeness table saved → %s", out / "store_completeness.csv")

        # Distribution of days present
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].hist(summary["n_days"], bins=50, edgecolor="k", alpha=0.7)
        axes[0].set_xlabel("Days present")
        axes[0].set_ylabel("# stores")
        axes[0].set_title("Distribution of per-store record count")

        axes[1].hist(summary["pct_present"], bins=50, edgecolor="k", alpha=0.7, color="orange")
        axes[1].set_xlabel("% days present (within own range)")
        axes[1].set_ylabel("# stores")
        axes[1].set_title("Intra-range coverage %")

        plt.tight_layout()
        fig.savefig(out / "store_completeness_dist.png", dpi=150)
        plt.close(fig)

    return summary


# ── 3. Coverage heatmap (sampled) ───────────────────────────────────
def coverage_heatmap(
    df: pd.DataFrame, config: dict, max_stores: int = 100, save: bool = True
) -> None:
    """Binary presence heatmap (date × store), sampled for readability."""
    sid = config["data"]["store_id_column"]
    dcol = config["data"]["date_column"]

    # sample stores for readability
    stores = df[sid].unique()
    if len(stores) > max_stores:
        rng = np.random.RandomState(42)
        stores = rng.choice(stores, max_stores, replace=False)

    sub = df[df[sid].isin(stores)]
    pivot = sub.pivot_table(index=sid, columns=dcol, values="footfall", aggfunc="count", fill_value=0)
    pivot = (pivot > 0).astype(int)

    fig, ax = plt.subplots(figsize=(20, max(8, max_stores // 5)))
    sns.heatmap(pivot, cbar=False, cmap="YlGn", ax=ax, xticklabels=30)
    ax.set_title(f"Daily presence heatmap (sampled {len(stores)} stores)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Store")
    plt.tight_layout()

    if save:
        out = _ensure_dir(OUTPUT_DIR)
        fig.savefig(out / "coverage_heatmap.png", dpi=120)
        plt.close(fig)
        logger.info("Coverage heatmap saved.")


# ── 4. Distribution analysis ────────────────────────────────────────
def distribution_analysis(df: pd.DataFrame, save: bool = True) -> dict:
    """Compute and plot distributions for numeric columns."""
    num_cols = ["footfall", "net_sales", "net_orders", "net_atv", "qms_entries", "eye_tests"]
    num_cols = [c for c in num_cols if c in df.columns]

    stats_dict: dict = {}
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for i, col in enumerate(num_cols):
        s = df[col].dropna()
        stats_dict[col] = {
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": float(s.std()),
            "skew": float(s.skew()),
            "kurtosis": float(s.kurtosis()),
            "min": float(s.min()),
            "max": float(s.max()),
            "pct_zero": float((s == 0).mean() * 100),
        }
        if i < len(axes):
            axes[i].hist(s.clip(upper=s.quantile(0.99)), bins=80, edgecolor="k", alpha=0.7)
            axes[i].set_title(f"{col} (clipped at P99)")
            axes[i].set_xlabel(col)

    for j in range(len(num_cols), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    if save:
        out = _ensure_dir(OUTPUT_DIR)
        fig.savefig(out / "distributions.png", dpi=150)
        plt.close(fig)
        pd.DataFrame(stats_dict).T.to_csv(out / "distribution_stats.csv")
    else:
        plt.close(fig)

    return stats_dict


# ── 5. Autocorrelation checks ───────────────────────────────────────
def autocorrelation_analysis(
    df: pd.DataFrame,
    config: dict,
    n_sample_stores: int = 9,
    max_lags: int = 60,
    save: bool = True,
) -> None:
    """Plot ACF/PACF for a sample of stores."""
    sid = config["data"]["store_id_column"]
    dcol = config["data"]["date_column"]
    target = config["data"]["target_column"]

    # Pick stores with full history
    counts = df.groupby(sid)[dcol].nunique()
    full_stores = counts[counts >= 300].index.tolist()
    rng = np.random.RandomState(42)
    sample = rng.choice(full_stores, min(n_sample_stores, len(full_stores)), replace=False)

    fig, axes = plt.subplots(len(sample), 2, figsize=(16, 3 * len(sample)))
    if len(sample) == 1:
        axes = axes.reshape(1, -1)

    for idx, store in enumerate(sample):
        ts = (
            df[df[sid] == store]
            .sort_values(dcol)
            .set_index(dcol)[target]
            .dropna()
        )
        if len(ts) < max_lags + 5:
            continue

        acf_vals = acf(ts, nlags=max_lags, fft=True)
        pacf_vals = pacf(ts, nlags=max_lags)

        axes[idx, 0].bar(range(len(acf_vals)), acf_vals, width=0.4, color="steelblue")
        axes[idx, 0].set_title(f"ACF – {store}")
        axes[idx, 0].axhline(1.96 / np.sqrt(len(ts)), ls="--", color="grey", lw=0.8)
        axes[idx, 0].axhline(-1.96 / np.sqrt(len(ts)), ls="--", color="grey", lw=0.8)

        axes[idx, 1].bar(range(len(pacf_vals)), pacf_vals, width=0.4, color="coral")
        axes[idx, 1].set_title(f"PACF – {store}")

    plt.tight_layout()
    if save:
        out = _ensure_dir(OUTPUT_DIR)
        fig.savefig(out / "autocorrelation.png", dpi=150)
        plt.close(fig)
        logger.info("ACF / PACF plots saved.")
    else:
        plt.close(fig)


# ── 6. Outlier flagging ─────────────────────────────────────────────
def flag_outliers(
    df: pd.DataFrame,
    config: dict,
    columns: Optional[list[str]] = None,
    iqr_factor: float = 3.0,
    zscore_thresh: float = 4.0,
    save: bool = True,
) -> pd.DataFrame:
    """
    Flag outliers per-store using IQR and Z-score methods.
    Returns a summary DataFrame of outlier counts per store × column.
    """
    sid = config["data"]["store_id_column"]
    target = config["data"]["target_column"]
    columns = columns or [target, "net_sales", "net_orders"]

    records = []
    for col in columns:
        for store, grp in df.groupby(sid):
            s = grp[col].dropna()
            if len(s) < 10:
                continue
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            iqr_outliers = int(((s < q1 - iqr_factor * iqr) | (s > q3 + iqr_factor * iqr)).sum())
            z = np.abs(stats.zscore(s, nan_policy="omit"))
            z_outliers = int((z > zscore_thresh).sum())
            records.append(
                {
                    "store_code": store,
                    "column": col,
                    "iqr_outliers": iqr_outliers,
                    "zscore_outliers": z_outliers,
                    "n_obs": len(s),
                }
            )

    outlier_df = pd.DataFrame(records)

    if save:
        out = _ensure_dir(OUTPUT_DIR)
        outlier_df.to_csv(out / "outlier_flags.csv", index=False)

        # Summary visual
        agg = outlier_df.groupby("column")[["iqr_outliers", "zscore_outliers"]].sum()
        fig, ax = plt.subplots(figsize=(8, 4))
        agg.plot.bar(ax=ax, edgecolor="k")
        ax.set_title("Total outlier counts by column")
        ax.set_ylabel("Count")
        plt.tight_layout()
        fig.savefig(out / "outlier_summary.png", dpi=150)
        plt.close(fig)
        logger.info("Outlier flags saved (%d records).", len(outlier_df))

    return outlier_df


# ── 7. Negative-value audit ─────────────────────────────────────────
def negative_value_audit(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Count negative values per numeric column."""
    num_cols = df.select_dtypes(include="number").columns
    neg_counts = {col: int((df[col] < 0).sum()) for col in num_cols}
    neg_df = pd.DataFrame.from_dict(neg_counts, orient="index", columns=["negative_count"])
    neg_df["pct"] = (neg_df["negative_count"] / len(df) * 100).round(4)
    if save:
        out = _ensure_dir(OUTPUT_DIR)
        neg_df.to_csv(out / "negative_values.csv")
    return neg_df


# ── Master runner ────────────────────────────────────────────────────
def run_eda(config_path: str = "config/config.yaml") -> None:
    """Execute full Phase-1 EDA pipeline."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config = load_config(config_path)
    df = load_raw_data(config=config)

    logger.info("=" * 60)
    logger.info("PHASE 1 – Exploratory Data Analysis")
    logger.info("=" * 60)

    # 1. Schema
    sr = schema_report(df)
    out = _ensure_dir(OUTPUT_DIR)
    sr.to_csv(out / "schema_report.csv")
    logger.info("Schema report:\n%s", sr.to_string())

    # 2. Completeness
    comp = completeness_audit(df, config)
    min_hist = config["data"]["min_history_days"]
    short = comp[comp["n_days"] < min_hist]
    logger.info(
        "Stores below %d-day threshold: %d / %d",
        min_hist,
        len(short),
        len(comp),
    )

    # 3. Coverage heatmap
    coverage_heatmap(df, config)

    # 4. Distributions
    dist = distribution_analysis(df)
    logger.info("Distribution summary:\n%s", pd.DataFrame(dist).T.to_string())

    # 5. Autocorrelation
    autocorrelation_analysis(df, config)

    # 6. Outliers
    outlier_df = flag_outliers(df, config)

    # 7. Negative values
    neg = negative_value_audit(df)
    logger.info("Negative value audit:\n%s", neg.to_string())

    logger.info("=" * 60)
    logger.info("EDA complete – outputs in %s", OUTPUT_DIR.resolve())
    logger.info("=" * 60)


if __name__ == "__main__":
    run_eda()
