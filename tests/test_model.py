"""Unit tests – Model smoke test (no GPU required)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_config_model_section():
    """Verify model config section is well-formed."""
    from src.ingestion.loader import load_config

    cfg = load_config("config/config.yaml")
    m = cfg["model"]
    assert m["max_encoder_length"] > 0
    assert m["max_prediction_length"] > 0
    assert 0 < m["dropout"] < 1
    assert len(m["quantiles"]) == 3
    assert m["quantiles"] == [0.1, 0.5, 0.9]


def test_drift_monitor():
    """Drift monitor runs without error on synthetic data."""
    import pandas as pd
    import numpy as np

    from src.serving.drift_monitor import compute_drift, monitor_batch

    ref = pd.Series(np.random.normal(50, 10, 500))
    cur = pd.Series(np.random.normal(50, 10, 500))
    result = compute_drift(ref, cur, "test_col")
    assert "ks_statistic" in result
    assert bool(result["drift_detected"]) in (True, False)

    ref_df = pd.DataFrame({"footfall": ref, "net_sales": ref * 100})
    cur_df = pd.DataFrame({"footfall": cur, "net_sales": cur * 100})
    drift_df = monitor_batch(ref_df, cur_df)
    assert len(drift_df) == 2


def test_api_health():
    """FastAPI health endpoint returns 200."""
    from fastapi.testclient import TestClient
    from src.serving.api import create_app

    # Create app with non-existent model path (health should still work)
    app = create_app(model_path="nonexistent.ckpt")
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is False
