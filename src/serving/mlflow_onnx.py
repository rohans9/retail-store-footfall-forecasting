"""
MLflow experiment tracking & ONNX model export.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


import numpy as np
import torch
import yaml
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet

logger = logging.getLogger(__name__)


# ── MLflow tracking ──────────────────────────────────────────────────

def log_experiment(
    config: dict,
    metrics: dict,
    best_params: Optional[dict] = None,
    model_path: Optional[str] = None,
) -> str:
    """Log hyper-parameters, metrics, and optionally the model to MLflow."""
    import mlflow

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    with mlflow.start_run() as run:
        # Log config
        mlflow.log_params({
            "max_encoder_length": config["model"]["max_encoder_length"],
            "max_prediction_length": config["model"]["max_prediction_length"],
            "hidden_size": config["model"]["hidden_size"],
            "attention_head_size": config["model"]["attention_head_size"],
            "dropout": config["model"]["dropout"],
            "learning_rate": config["model"]["learning_rate"],
            "batch_size": config["model"]["batch_size"],
            "max_epochs": config["model"]["max_epochs"],
            "seed": config["seed"],
        })

        if best_params:
            mlflow.log_params({f"optuna_{k}": v for k, v in best_params.items()})

        mlflow.log_metrics(metrics)

        if model_path and Path(model_path).exists():
            mlflow.log_artifact(model_path)

        # Log config file
        mlflow.log_artifact("config/config.yaml")

        run_id = run.info.run_id
        logger.info("MLflow run logged: %s", run_id)
        return run_id


# ── ONNX export ──────────────────────────────────────────────────────

def export_to_onnx(
    model: "TemporalFusionTransformer",
    dataset: "TimeSeriesDataSet",
    output_path: str = "checkpoints/tft/model.onnx",
) -> str:
    """
    Export TFT to ONNX format for portable inference.

    Note: PyTorch Forecasting's TFT has complex inputs, so we export a
    wrapper that accepts flattened tensor inputs.
    """
    from pytorch_forecasting import TemporalFusionTransformer

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    dl = dataset.to_dataloader(train=False, batch_size=1, num_workers=0)
    batch = next(iter(dl))
    x, _ = batch

    # Flatten to a simple dict of tensors for scripting
    try:
        torch.onnx.export(
            model,
            (x,),
            output_path,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
            opset_version=14,
            do_constant_folding=True,
        )
        logger.info("ONNX model exported → %s", output_path)
    except Exception as e:
        logger.warning(
            "ONNX export failed (TFT has complex graph): %s. "
            "Consider using TorchScript instead.",
            e,
        )
        # Fallback: save TorchScript
        ts_path = output_path.replace(".onnx", ".pt")
        scripted = torch.jit.trace(model, (x,), strict=False)
        scripted.save(ts_path)
        logger.info("TorchScript model saved → %s", ts_path)
        return ts_path

    return output_path
