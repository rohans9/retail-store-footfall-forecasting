"""
Master orchestration script — runs all phases end-to-end.
Usage:
    python scripts/run_pipeline.py                    # all phases
    python scripts/run_pipeline.py --phase eda        # only EDA
    python scripts/run_pipeline.py --phase preprocess  # only preprocessing
    python scripts/run_pipeline.py --phase train       # only training
    python scripts/run_pipeline.py --phase evaluate    # only evaluation
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ingestion.loader import load_config, load_raw_data


def setup_logging(config: dict) -> None:
    logging.basicConfig(
        level=getattr(logging, config["logging"]["level"]),
        format=config["logging"]["format"],
    )


# ── Phase runners ────────────────────────────────────────────────────

def phase_eda(config: dict) -> None:
    from src.eda.eda_report import run_eda
    run_eda(config_path="config/config.yaml")


def phase_preprocess(config: dict):
    from src.features.preprocessing import run_preprocessing
    from src.features.feature_engineering import run_feature_engineering

    df = load_raw_data(config=config)
    df = run_preprocessing(df, config)
    df = run_feature_engineering(df, config)

    out = Path(config["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "features.parquet", index=False)
    logging.getLogger(__name__).info("Saved feature table → %s", out / "features.parquet")
    return df


def phase_train(config: dict):
    import pandas as pd
    from src.features.feature_engineering import temporal_split
    from src.training.dataset import build_training_dataset, build_val_dataset
    from src.training.model import train_tft

    processed = Path(config["data"]["processed_dir"]) / "features.parquet"
    if not processed.exists():
        logging.getLogger(__name__).info("Feature table not found – running preprocessing …")
        df = phase_preprocess(config)
    else:
        df = pd.read_parquet(processed)

    train_df, val_df, test_df = temporal_split(df, config)

    train_ds = build_training_dataset(train_df, config)
    val_ds = build_val_dataset(train_df, val_df, train_ds)

    tft, trainer = train_tft(train_ds, val_ds, config)

    # Save best checkpoint path
    best = trainer.checkpoint_callback.best_model_path
    Path("checkpoints/tft").mkdir(parents=True, exist_ok=True)
    if best:
        import shutil
        shutil.copy(best, "checkpoints/tft/best.ckpt")
    return tft, train_ds, train_df, val_df, test_df


def phase_evaluate(config: dict):
    import pandas as pd
    from pytorch_forecasting import TemporalFusionTransformer
    from src.features.feature_engineering import temporal_split
    from src.training.dataset import build_training_dataset, build_val_dataset, build_test_dataset
    from src.evaluation.metrics import compute_all_metrics, segmented_evaluation, history_length_buckets
    from src.evaluation.baselines import run_baselines
    from src.evaluation.interpretability import (
        extract_variable_importance,
        extract_attention_weights,
        plot_prediction_samples,
    )
    from src.serving.mlflow_onnx import log_experiment

    lg = logging.getLogger(__name__)

    processed = Path(config["data"]["processed_dir"]) / "features.parquet"
    df = pd.read_parquet(processed)
    train_df, val_df, test_df = temporal_split(df, config)

    train_ds = build_training_dataset(train_df, config)
    test_ds = build_test_dataset(train_df, val_df, test_df, train_ds)

    ckpt = "checkpoints/tft/best.ckpt"
    tft = TemporalFusionTransformer.load_from_checkpoint(ckpt)
    tft.eval()

    # TFT predictions
    test_dl = test_ds.to_dataloader(train=False, batch_size=256, num_workers=0)
    raw = tft.predict(test_dl, mode="raw")
    preds = raw["prediction"].detach().cpu().numpy()  # (N, horizon, 3)

    # Flatten for row-level metrics (use step-0 for simplicity in table)
    # In production, evaluate per-step as well
    # For the segmented table we need actual vs pred per row
    lg.info("TFT prediction shape: %s", preds.shape)

    # Run baselines
    val_ds = build_val_dataset(train_df, val_df, train_ds)
    test_df_bl = run_baselines(train_df, val_df, test_df.copy(), config)

    # Interpretability
    vi = extract_variable_importance(tft, test_ds)
    attn = extract_attention_weights(tft, test_ds)
    plot_prediction_samples(tft, test_ds)

    # Log to MLflow
    # Compute global metrics on first-step predictions
    # (full multi-horizon eval would iterate over steps)
    global_metrics = compute_all_metrics(
        y_true=test_df_bl[config["data"]["target_column"]].values[:preds.shape[0]],
        y_pred_p50=preds[:, 0, 1],
        y_pred_p10=preds[:, 0, 0],
        y_pred_p90=preds[:, 0, 2],
    )
    lg.info("Global TFT metrics: %s", global_metrics)

    log_experiment(config, global_metrics, model_path=ckpt)
    lg.info("Evaluation complete.")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Retail Footfall Forecasting Pipeline")
    parser.add_argument(
        "--phase",
        choices=["eda", "preprocess", "train", "evaluate", "all"],
        default="all",
    )
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config)

    phases = {
        "eda": phase_eda,
        "preprocess": phase_preprocess,
        "train": phase_train,
        "evaluate": phase_evaluate,
    }

    if args.phase == "all":
        for name, fn in phases.items():
            fn(config)
    else:
        phases[args.phase](config)


if __name__ == "__main__":
    main()
