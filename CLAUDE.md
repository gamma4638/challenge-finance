# Challenge Finance — SPY Price Prediction

## Overview

CNN+LSTM hybrid model for SPY ETF price prediction using technical indicators and Warren Buffett letter text features.

## Project Structure

```
src/
  config.py          # YAML config with nested dataclasses
  cli.py             # CLI entry point (spy-predict command)
  data/
    price_loader.py  # Yahoo Finance OHLCV download with CSV caching
    text_loader.py   # Buffett letter loading from HuggingFace
    text_features.py # Claude API text feature extraction
    dataset.py       # PyTorch sliding window dataset
  features/
    technical.py     # 14 technical indicators (SMA, EMA, RSI, MACD, BB, ATR, etc.)
    differencing.py  # Price differencing for stationarity
    pipeline.py      # Feature orchestration: prices -> indicators -> text -> target
  model/
    cnn_lstm.py      # CNN+LSTM hybrid architecture
    trainer.py       # Training loop with early stopping + LR scheduling
    predictor.py     # Inference and price restoration
  evaluation/
    metrics.py       # RMSE, MAE, MAPE, Directional Accuracy
  optimization/
    optuna_search.py # Optuna hyperparameter optimization
  utils/
    reproducibility.py
    visualization.py
    logging.py
config/
  default.yaml           # Default config (2015~, tech+text)
  extended_period.yaml   # Extended period (2000~, tech only)
```

## Commands

```bash
# Install
pip install -e .

# CLI commands (all accept --config/-c flag)
spy-predict download                           # Download price data
spy-predict features                           # Build feature matrix
spy-predict train                              # Train model
spy-predict evaluate                           # Evaluate on test set
spy-predict optimize                           # Optuna HPO
spy-predict pipeline                           # Full end-to-end

# With custom config
spy-predict --config config/extended_period.yaml features
```

## Config System

YAML configs map to nested Python dataclasses (`src/config.py`). Key settings:

- `data.start_date`: Training data start (default: "2015-01-01")
- `features.use_text`: Enable/disable text features (default: true)
- `features.prediction_horizon`: Days ahead to predict (default: 5)
- `model.lookback_window`: Input sequence length (default: 60)
- `train.patience`: Early stopping patience (default: 15)

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `report.ipynb` | Full analysis report with training, metrics, and visualizations |
| `experiment_period_extension.ipynb` | Period extension experiment (3 configs compared) |

## Data

- `data/` is gitignored. First run downloads from Yahoo Finance.
- Cache filenames include start year: `spy_ohlcv_2015.csv`, `spy_ohlcv_2000.csv`
- Text feature cache: `data/cache/text_features.json`

## Key Design Decisions

- **Chronological split** (70/15/15): No shuffling to prevent data leakage
- **Scaler fit on train only**: StandardScaler fitted on training set, applied to val/test
- **Differenced targets**: Predict price deltas (Close[t+h] - Close[t]) for stationarity
- **Dynamic feature columns**: `split_and_scale()` auto-discovers features by excluding known non-feature columns
