"""Unit tests – Data ingestion & schema validation."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.loader import validate_schema, store_coverage_summary, load_config


@pytest.fixture
def sample_df():
    """Minimal valid DataFrame matching expected schema."""
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "date": pd.to_datetime(["2025-04-01", "2025-04-02", "2025-04-01", "2025-04-02"]),
            "store_code": ["S1", "S1", "S2", "S2"],
            "store_name": ["Store One", "Store One", "Store Two", "Store Two"],
            "net_sales": [100.0, 200.0, 150.0, 250.0],
            "net_atv": [50.0, 60.0, 55.0, 65.0],
            "net_orders": [2, 3, 3, 4],
            "footfall": [10, 15, 20, 25],
            "ff_conv_pct": [0.2, 0.2, 0.15, 0.16],
            "qms_entries": [5, 6, 8, 9],
            "remote_eye_tests": [0, 0, 1, 1],
            "eye_tests": [3, 4, 5, 6],
            "eye_test_to_ff": [0.3, 0.27, 0.25, 0.24],
            "et_conversion_pct": [1.0, 1.0, 1.0, 1.0],
        }
    )


def test_validate_schema_passes(sample_df):
    """No error when all expected columns are present."""
    validate_schema(sample_df)


def test_validate_schema_fails():
    """Should raise ValueError when columns are missing."""
    df = pd.DataFrame({"id": [1], "date": ["2025-04-01"]})
    with pytest.raises(ValueError, match="Missing columns"):
        validate_schema(df)


def test_store_coverage_summary(sample_df):
    config = {
        "data": {"store_id_column": "store_code", "date_column": "date"},
    }
    summary = store_coverage_summary(sample_df, config)
    assert len(summary) == 2  # two stores
    assert "n_days" in summary.columns
    assert summary.loc["S1", "n_days"] == 2


def test_config_loads():
    """Config file exists and parses."""
    cfg = load_config("config/config.yaml")
    assert "data" in cfg
    assert "model" in cfg
    assert cfg["seed"] == 42
