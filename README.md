# Retail Footfall Forecasting – TFT

Production-grade multi-horizon footfall forecasting for 2,000+ retail stores using a **Temporal Fusion Transformer** (TFT) with quantile regression.

## Architecture

```
storewise_daily.csv
        │
  ┌─────▼──────┐
  │  Ingestion  │  schema validation, type coercion
  └─────┬───────┘
        │
  ┌─────▼──────┐
  │    EDA      │  distributions, ACF, outliers, coverage maps
  └─────┬───────┘
        │
  ┌─────▼───────────┐
  │  Preprocessing   │  abs-fix, gap classification, imputation, calendar expansion
  └─────┬────────────┘
        │
  ┌─────▼───────────────┐
  │  Feature Engineering │  lags, rolling stats, calendar/holidays, static covariates
  └─────┬────────────────┘
        │
  ┌─────▼──────────┐
  │  TFT Training   │  PyTorch Forecasting + Lightning, Optuna HPO
  └─────┬───────────┘
        │
  ┌─────▼──────────┐
  │  Evaluation     │  MAE/RMSE/MAPE/sMAPE/QL/PI + baselines + interpretability
  └─────┬───────────┘
        │
  ┌─────▼─────────┐
  │  Serving (API) │  FastAPI /forecast/{store_id}, MLflow, ONNX, Docker
  └────────────────┘
```

## Project Structure

```
forecasting/
├── config/config.yaml          # All hyperparameters & paths
├── src/
│   ├── ingestion/loader.py     # Data loading & schema validation
│   ├── eda/eda_report.py       # Phase 1: Full EDA
│   ├── features/
│   │   ├── preprocessing.py    # Phase 2a: Cleaning & imputation
│   │   ├── calendar_features.py# Indian holidays & calendar
│   │   └── feature_engineering.py # Phase 2b: Lags, rolling, statics
│   ├── training/
│   │   ├── dataset.py          # TimeSeriesDataSet construction
│   │   ├── model.py            # TFT build, train, cold-start
│   │   └── tune.py             # Optuna hyper-parameter search
│   ├── evaluation/
│   │   ├── metrics.py          # MAE, RMSE, MAPE, sMAPE, QL, PI
│   │   ├── baselines.py        # Naïve, SARIMA, LightGBM
│   │   └── interpretability.py # Attention weights, variable importance
│   └── serving/
│       ├── api.py              # FastAPI endpoint
│       ├── mlflow_onnx.py      # MLflow logging & ONNX export
│       └── drift_monitor.py    # KS-test based drift detection
├── scripts/run_pipeline.py     # Master orchestrator
├── tests/                      # Unit & smoke tests
├── Dockerfile + docker-compose.yml
├── .github/workflows/ci.yml   # GitHub Actions CI/CD
└── requirements.txt
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run EDA only
python scripts/run_pipeline.py --phase eda

# 3. Run preprocessing + feature engineering
python scripts/run_pipeline.py --phase preprocess

# 4. Train TFT
python scripts/run_pipeline.py --phase train

# 5. Evaluate + baselines + interpretability
python scripts/run_pipeline.py --phase evaluate

# 6. Run everything end-to-end
python scripts/run_pipeline.py --phase all

# 7. Start API server
uvicorn src.serving.api:app --host 0.0.0.0 --port 8000

# 8. Query forecast
curl "http://localhost:8000/forecast/LKST199?horizon=7"
```

## Docker

```bash
docker-compose up --build
# API at http://localhost:8000
# MLflow UI at http://localhost:5000
```

## Data Sanity & Missing Value Strategy

| Gap Length   | Strategy                                 | Flag          |
|-------------|------------------------------------------|---------------|
| 1–3 days    | Forward-fill from last known value       | is_imputed=1  |
| 4–14 days   | Fill with zeros (assumed closure)        | is_imputed=1  |
| >14 days    | Structural break → split or exclude      | Rows dropped  |

Negative `net_sales` and `net_orders` are converted to absolute values before any processing.

## Model Details

- **Single global TFT** across all 2,930 stores (no per-store retraining)
- **Quantile regression**: P10, P50 (point), P90
- **Multi-horizon**: 7-day and 28-day forecasts
- **Encoder length**: 90 days lookback
- **Cold-start**: stores with < encoder_length days are padded with global median

## Evaluation Metrics

MAE, RMSE, MAPE, sMAPE, Quantile Loss (P10/P50/P90), 80% Prediction Interval coverage. Segmented by store, region, and history-length bucket.

## Reproducibility

- Fixed seed (42) for all random operations
- `pytorch_lightning.seed_everything` + deterministic CUDA
- Versioned config in `config/config.yaml`

## License

Internal use only.
