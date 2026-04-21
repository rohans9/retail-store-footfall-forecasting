"""Unit tests – Feature engineering & preprocessing."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features.preprocessing import (
    fix_negative_values,
    _consecutive_groups,
)
from src.evaluation.metrics import mae, rmse, mape, smape, quantile_loss, pi_coverage


# ── Preprocessing tests ─────────────────────────────────────────────

def test_fix_negative_values():
    df = pd.DataFrame({"net_sales": [-100, 200, -50], "net_orders": [-1, 5, -3]})
    result = fix_negative_values(df)
    assert (result["net_sales"] >= 0).all()
    assert (result["net_orders"] >= 0).all()
    assert result["net_sales"].iloc[0] == 100
    assert result["net_orders"].iloc[2] == 3


def test_consecutive_groups():
    mask = pd.Series([False, True, True, False, True, True, True, False])
    groups = _consecutive_groups(mask)
    assert groups == [(1, 2), (4, 3)]


def test_consecutive_groups_empty():
    mask = pd.Series([False, False, False])
    assert _consecutive_groups(mask) == []


# ── Metric tests ─────────────────────────────────────────────────────

def test_mae():
    y = np.array([10, 20, 30])
    p = np.array([12, 18, 33])
    # |10-12|=2, |20-18|=2, |30-33|=3 → mean = 7/3 ≈ 2.333
    assert mae(y, p) == pytest.approx(7.0 / 3.0)


def test_rmse():
    y = np.array([10.0, 20.0, 30.0])
    p = np.array([10.0, 20.0, 30.0])
    assert rmse(y, p) == 0.0


def test_mape():
    y = np.array([100.0, 200.0])
    p = np.array([110.0, 190.0])
    assert mape(y, p) == pytest.approx(7.5, rel=0.01)


def test_smape():
    y = np.array([100.0, 200.0])
    p = np.array([100.0, 200.0])
    assert smape(y, p) == 0.0


def test_quantile_loss():
    y = np.array([10.0, 20.0, 30.0])
    p = np.array([12.0, 18.0, 28.0])
    ql = quantile_loss(y, p, 0.5)
    assert ql > 0


def test_pi_coverage():
    y = np.array([10, 20, 30, 40, 50])
    lo = np.array([5, 15, 25, 35, 45])
    hi = np.array([15, 25, 35, 45, 55])
    assert pi_coverage(y, lo, hi) == 1.0

    hi2 = np.array([9, 19, 29, 39, 49])
    assert pi_coverage(y, lo, hi2) == 0.0
