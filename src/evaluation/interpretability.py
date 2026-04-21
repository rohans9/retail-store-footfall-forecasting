"""
Phase 4c – TFT Interpretability
=================================
Extract attention weights and variable importance from the trained TFT.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path("outputs/interpretability")


def _ensure_dir(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    return d


def extract_variable_importance(
    tft: TemporalFusionTransformer,
    test_ds: TimeSeriesDataSet,
    save: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Extract encoder & decoder variable importances via TFT's
    built-in ``interpret_output``.

    Returns dict of DataFrames keyed by importance type.
    """
    test_dl = test_ds.to_dataloader(train=False, batch_size=256, num_workers=0)

    raw_preds, idx = tft.predict(test_dl, return_x=True, mode="raw")
    interpretation = tft.interpret_output(raw_preds, reduction="mean")

    results = {}
    out = _ensure_dir(OUTPUT_DIR)

    for key in ("encoder_variables", "decoder_variables", "static_variables"):
        if key in interpretation:
            imp = interpretation[key]
            if isinstance(imp, torch.Tensor):
                imp = imp.detach().cpu().numpy()

            # Map to variable names
            if key == "encoder_variables":
                names = tft.encoder_variables
            elif key == "decoder_variables":
                names = tft.decoder_variables
            elif key == "static_variables":
                names = tft.static_variables
            else:
                names = [f"var_{i}" for i in range(len(imp))]

            df_imp = pd.DataFrame({"variable": names, "importance": imp.flatten()}).sort_values(
                "importance", ascending=False
            )
            results[key] = df_imp

            if save:
                df_imp.to_csv(out / f"{key}_importance.csv", index=False)

                # Bar chart
                fig, ax = plt.subplots(figsize=(10, max(4, len(df_imp) * 0.3)))
                ax.barh(df_imp["variable"], df_imp["importance"], color="steelblue")
                ax.invert_yaxis()
                ax.set_title(f"Variable importance – {key}")
                ax.set_xlabel("Importance")
                plt.tight_layout()
                fig.savefig(out / f"{key}_importance.png", dpi=150)
                plt.close(fig)

    logger.info("Variable importance extracted for %d categories.", len(results))
    return results


def extract_attention_weights(
    tft: TemporalFusionTransformer,
    test_ds: TimeSeriesDataSet,
    n_samples: int = 5,
    save: bool = True,
) -> np.ndarray:
    """
    Extract temporal self-attention patterns for a sample of predictions.
    Returns attention weight tensor and optionally saves heatmap.
    """
    test_dl = test_ds.to_dataloader(train=False, batch_size=n_samples, num_workers=0)
    batch = next(iter(test_dl))

    with torch.no_grad():
        out = tft(batch[0])

    # Attention weights shape: (batch, heads, decoder_steps, encoder_steps)
    attn = out.get("attention", None)
    if attn is None:
        logger.warning("No attention weights found in model output.")
        return np.array([])

    attn_np = attn.detach().cpu().numpy()

    if save:
        out_dir = _ensure_dir(OUTPUT_DIR)
        # Average over heads for the first sample
        avg_attn = attn_np[0].mean(axis=0)  # (decoder, encoder)
        fig, ax = plt.subplots(figsize=(12, 6))
        im = ax.imshow(avg_attn, aspect="auto", cmap="viridis")
        ax.set_xlabel("Encoder time steps")
        ax.set_ylabel("Decoder (forecast) steps")
        ax.set_title("TFT Temporal Attention (sample 0, avg over heads)")
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        fig.savefig(out_dir / "attention_heatmap.png", dpi=150)
        plt.close(fig)
        logger.info("Attention heatmap saved.")

    return attn_np


def plot_prediction_samples(
    tft: TemporalFusionTransformer,
    test_ds: TimeSeriesDataSet,
    n_plots: int = 6,
    save: bool = True,
) -> None:
    """Plot sample forecasts with confidence bands."""
    test_dl = test_ds.to_dataloader(train=False, batch_size=n_plots, num_workers=0)

    raw_preds, x = tft.predict(test_dl, return_x=True, mode="raw")
    preds = raw_preds["prediction"]  # (batch, horizon, quantiles)

    out_dir = _ensure_dir(OUTPUT_DIR)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for i in range(min(n_plots, preds.shape[0])):
        ax = axes[i]
        p = preds[i].detach().cpu().numpy()
        horizon = np.arange(p.shape[0])

        # Quantile indices: 0=P10, 1=P50, 2=P90
        ax.fill_between(horizon, p[:, 0], p[:, 2], alpha=0.25, color="steelblue", label="P10–P90")
        ax.plot(horizon, p[:, 1], "b-", lw=2, label="P50 (median)")

        # Actuals from encoder if available
        enc_target = x["encoder_target"][i].detach().cpu().numpy()
        enc_x = np.arange(-len(enc_target), 0)
        ax.plot(enc_x, enc_target, "k-", lw=1, alpha=0.6, label="Historical")

        ax.set_title(f"Sample {i}")
        ax.set_xlabel("Days")
        ax.legend(fontsize=7)

    plt.suptitle("TFT Forecast Samples with 80% PI", fontsize=14)
    plt.tight_layout()
    if save:
        fig.savefig(out_dir / "forecast_samples.png", dpi=150)
        plt.close(fig)
    else:
        plt.close(fig)
    logger.info("Forecast sample plots saved.")
