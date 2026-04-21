"""
Phase 3c – Optuna hyper-parameter tuning for TFT.
===================================================
Tunes hidden_size, attention_head_size, dropout, learning_rate,
and hidden_continuous_size by minimising validation quantile loss.
"""

from __future__ import annotations

import logging
from typing import Optional

import optuna
import lightning.pytorch as pl
from pytorch_forecasting import TimeSeriesDataSet

from src.ingestion.loader import load_config
from src.training.model import build_tft, set_seed

logger = logging.getLogger(__name__)


def _objective(
    trial: optuna.Trial,
    training_dataset: TimeSeriesDataSet,
    val_dataset: TimeSeriesDataSet,
    config: dict,
) -> float:
    """Single Optuna trial."""
    set_seed(config["seed"])
    mcfg = config["model"]

    lr = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    hidden = trial.suggest_categorical("hidden_size", [32, 64, 128])
    heads = trial.suggest_categorical("attention_head_size", [1, 2, 4])
    drop = trial.suggest_float("dropout", 0.05, 0.3)
    hcs = trial.suggest_categorical("hidden_continuous_size", [16, 32, 64])

    tft = build_tft(
        training_dataset,
        config,
        learning_rate=lr,
        hidden_size=hidden,
        attention_head_size=heads,
        dropout=drop,
        hidden_continuous_size=hcs,
    )

    train_dl = training_dataset.to_dataloader(
        train=True, batch_size=mcfg["batch_size"], num_workers=0
    )
    val_dl = val_dataset.to_dataloader(
        train=False, batch_size=mcfg["batch_size"] * 2, num_workers=0
    )

    trainer = pl.Trainer(
        max_epochs=min(10, mcfg["max_epochs"]),
        accelerator="auto",
        gradient_clip_val=mcfg["gradient_clip_val"],
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[
            pl.callbacks.EarlyStopping(monitor="val_loss", patience=3, mode="min"),
        ],
        logger=False,
        deterministic=True,
    )

    trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)
    return trainer.callback_metrics["val_loss"].item()


def run_optuna_tuning(
    training_dataset: TimeSeriesDataSet,
    val_dataset: TimeSeriesDataSet,
    config: Optional[dict] = None,
) -> optuna.Study:
    """Launch Optuna study and return the study object."""
    if config is None:
        config = load_config()

    ocfg = config["optuna"]

    study = optuna.create_study(direction="minimize", study_name="tft_hp_search")
    study.optimize(
        lambda trial: _objective(trial, training_dataset, val_dataset, config),
        n_trials=ocfg["n_trials"],
        timeout=ocfg["timeout"],
        show_progress_bar=True,
    )

    logger.info("Best trial: %s (val_loss=%.4f)", study.best_params, study.best_value)
    return study
