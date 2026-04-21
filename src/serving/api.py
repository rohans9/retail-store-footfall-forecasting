"""
Phase 5a – FastAPI serving endpoint
=====================================
``/forecast/{store_id}`` → point forecasts + confidence intervals (JSON).
``/health`` → liveness check.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
import torch
import yaml
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# ── Pydantic response models ────────────────────────────────────────

class ForecastDay(BaseModel):
    day: int
    date: str
    point_forecast: float
    lower_bound_p10: float
    upper_bound_p90: float


class ForecastResponse(BaseModel):
    store_id: str
    horizon_days: int
    forecasts: list[ForecastDay]
    model_version: str
    generated_at: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


# ── App factory ──────────────────────────────────────────────────────

def create_app(
    model_path: str = "checkpoints/tft/best.ckpt",
    config_path: str = "config/config.yaml",
    data_path: Optional[str] = None,
) -> FastAPI:
    """
    Build the FastAPI application.  The model & dataset metadata are loaded
    once at startup to avoid per-request overhead.
    """
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        """Load model & data at startup."""
        from pytorch_forecasting import TemporalFusionTransformer

        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        application.state.config = cfg
        application.state.model = None
        application.state.data = None

        if Path(model_path).exists():
            application.state.model = TemporalFusionTransformer.load_from_checkpoint(model_path)
            application.state.model.eval()
            logger.info("Model loaded from %s", model_path)
        else:
            logger.warning("Model checkpoint not found at %s – serving will fail.", model_path)

        dp = data_path or cfg["data"].get("processed_dir", "data/processed")
        processed = Path(dp) / "features.parquet"
        if processed.exists():
            application.state.data = pd.read_parquet(processed)
            logger.info("Feature data loaded: %s rows.", f"{len(application.state.data):,}")

        yield  # ── app is running ──

    app = FastAPI(
        title="Retail Footfall Forecasting API",
        version="1.0.0",
        description="Multi-horizon footfall forecasts with TFT quantile regression.",
        lifespan=lifespan,
    )

    # ── Endpoints ────────────────────────────────────────────────────

    @app.get("/health", response_model=HealthResponse)
    async def health():
        return HealthResponse(
            status="ok",
            model_loaded=getattr(app.state, "model", None) is not None,
        )

    @app.get("/forecast/{store_id}", response_model=ForecastResponse)
    async def forecast(
        store_id: str,
        horizon: int = Query(default=7, ge=1, le=28, description="Forecast horizon (1–28 days)"),
    ):
        model = getattr(app.state, "model", None)
        data = getattr(app.state, "data", None)
        config = getattr(app.state, "config", None)

        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded.")
        if data is None:
            raise HTTPException(status_code=503, detail="Feature data not loaded.")

        sid = config["data"]["store_id_column"]
        dcol = config["data"]["date_column"]

        store_data = data[data[sid] == store_id]
        if store_data.empty:
            raise HTTPException(status_code=404, detail=f"Store '{store_id}' not found.")

        # Build prediction input
        from pytorch_forecasting import TimeSeriesDataSet

        enc_len = config["model"]["max_encoder_length"]
        store_data = store_data.sort_values("time_idx").tail(enc_len + horizon)

        try:
            # Create a minimal dataset for prediction
            pred_ds = TimeSeriesDataSet.from_parameters(
                model.dataset_parameters,
                store_data,
                predict=True,
                stop_randomization=True,
            )
            pred_dl = pred_ds.to_dataloader(train=False, batch_size=1, num_workers=0)
            raw = model.predict(pred_dl, mode="raw")
            preds = raw["prediction"][0].detach().cpu().numpy()  # (horizon, quantiles)
        except Exception as e:
            logger.error("Prediction failed for %s: %s", store_id, e)
            raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

        # Build response
        last_date = pd.Timestamp(store_data[dcol].max())
        forecasts = []
        for d in range(min(horizon, preds.shape[0])):
            fdate = last_date + pd.Timedelta(days=d + 1)
            forecasts.append(
                ForecastDay(
                    day=d + 1,
                    date=fdate.strftime("%Y-%m-%d"),
                    point_forecast=round(float(np.maximum(preds[d, 1], 0)), 1),  # P50
                    lower_bound_p10=round(float(np.maximum(preds[d, 0], 0)), 1),
                    upper_bound_p90=round(float(np.maximum(preds[d, 2], 0)), 1),
                )
            )

        from datetime import datetime

        return ForecastResponse(
            store_id=store_id,
            horizon_days=horizon,
            forecasts=forecasts,
            model_version="1.0.0",
            generated_at=datetime.utcnow().isoformat() + "Z",
        )

    return app


# ── Entrypoint ──────────────────────────────────────────────────────

app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.serving.api:app", host="0.0.0.0", port=8000, reload=False)
