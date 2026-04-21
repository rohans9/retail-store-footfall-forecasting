"""
Phase 3b – TFT model definition, training loop & cold-start handling.
=====================================================================
Uses PyTorch Forecasting's ``TemporalFusionTransformer`` with
quantile regression (P10, P50, P90).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional
import pandas as pd

import numpy as np
import lightning.pytorch as pl
import torch
from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_forecasting import TimeSeriesDataSet
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint

from src.ingestion.loader import load_config

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Enforce full reproducibility."""
    pl.seed_everything(seed, workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_tft(
    training_dataset: TimeSeriesDataSet,
    config: Optional[dict] = None,
    learning_rate: Optional[float] = None,
    hidden_size: Optional[int] = None,
    attention_head_size: Optional[int] = None,
    dropout: Optional[float] = None,
    hidden_continuous_size: Optional[int] = None,
) -> TemporalFusionTransformer:
    """
    Instantiate TFT from dataset metadata & config, with optional
    hyper-parameter overrides (e.g. from Optuna).
    """
    if config is None:
        config = load_config()
    mcfg = config["model"]

    quantiles = mcfg.get("quantiles", [0.1, 0.5, 0.9])

    tft = TemporalFusionTransformer.from_dataset(
        training_dataset,
        learning_rate=learning_rate or mcfg["learning_rate"],
        hidden_size=hidden_size or mcfg["hidden_size"],
        attention_head_size=attention_head_size or mcfg["attention_head_size"],
        dropout=dropout or mcfg["dropout"],
        hidden_continuous_size=hidden_continuous_size or mcfg["hidden_continuous_size"],
        loss=QuantileLoss(quantiles=quantiles),
        optimizer="adamw",
        reduce_on_plateau_patience=3,
        log_interval=10,
        log_val_interval=1,
    )

    n_params = sum(p.numel() for p in tft.parameters())
    logger.info("TFT instantiated: %.2f M parameters.", n_params / 1e6)
    return tft


def get_callbacks(config: dict) -> list:
    """Standard Lightning callbacks."""
    mcfg = config["model"]
    return [
        EarlyStopping(
            monitor="val_loss",
            patience=mcfg["early_stop_patience"],
            mode="min",
            verbose=True,
        ),
        LearningRateMonitor(),
        ModelCheckpoint(
            dirpath="checkpoints/tft",
            filename="tft-{epoch:02d}-{val_loss:.4f}",
            monitor="val_loss",
            mode="min",
            save_top_k=2,
        ),
    ]


def train_tft(
    training_dataset: TimeSeriesDataSet,
    val_dataset: TimeSeriesDataSet,
    config: Optional[dict] = None,
    **tft_kwargs,
) -> tuple[TemporalFusionTransformer, pl.Trainer]:
    """Full training loop with callbacks, logging, and checkpointing."""
    if config is None:
        config = load_config()
    mcfg = config["model"]

    set_seed(config["seed"])

    train_dl = training_dataset.to_dataloader(
        train=True, batch_size=mcfg["batch_size"], num_workers=0
    )
    val_dl = val_dataset.to_dataloader(
        train=False, batch_size=mcfg["batch_size"] * 2, num_workers=0
    )

    tft = build_tft(training_dataset, config, **tft_kwargs)
    callbacks = get_callbacks(config)

    trainer = pl.Trainer(
        max_epochs=mcfg["max_epochs"],
        accelerator="auto",
        gradient_clip_val=mcfg["gradient_clip_val"],
        callbacks=callbacks,
        enable_progress_bar=True,
        deterministic=True,
        logger=pl.loggers.TensorBoardLogger("lightning_logs"),
    )

    logger.info("Starting TFT training (max_epochs=%d) …", mcfg["max_epochs"])
    trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)

    # Load best checkpoint
    best_path = trainer.checkpoint_callback.best_model_path
    if best_path:
        logger.info("Loading best checkpoint: %s", best_path)
        tft = TemporalFusionTransformer.load_from_checkpoint(best_path)

    return tft, trainer


# ── Cold-start handling ──────────────────────────────────────────────

def cold_start_forecast(
    store_id: str,
    df_all: "pd.DataFrame",
    tft: TemporalFusionTransformer,
    training_dataset: TimeSeriesDataSet,
    config: dict,
) -> dict:
    """
    For stores with very short history (<encoder_length), fall back to
    the global model's prediction by padding with group-median values.
    Returns dict with point and quantile forecasts.
    """
    sid = config["data"]["store_id_column"]
    target = config["data"]["target_column"]
    enc_len = config["model"]["max_encoder_length"]

    store_data = df_all[df_all[sid] == store_id].sort_values("time_idx")
    actual_len = len(store_data)

    if actual_len >= enc_len:
        # No cold-start needed — use normal prediction
        return None

    # Pad with the global median for missing encoder history
    median_vals = df_all.groupby("time_idx")[target].median()
    pad_len = enc_len - actual_len
    first_tidx = store_data["time_idx"].min()

    pad_indices = list(range(first_tidx - pad_len, first_tidx))
    pad_df = store_data.iloc[:1].copy()  # template row
    pad_rows = []
    for ti in pad_indices:
        row = pad_df.copy()
        row["time_idx"] = ti
        row[target] = median_vals.get(ti, df_all[target].median())
        pad_rows.append(row)

    if pad_rows:
        padded = pd.concat(pad_rows + [store_data], ignore_index=True)
    else:
        padded = store_data

    logger.info(
        "Cold-start for %s: padded %d → %d rows.",
        store_id,
        actual_len,
        len(padded),
    )
    return padded
