"""CLI entry point for the SPY prediction pipeline."""

import argparse
import logging
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.utils.logging import setup_logging
from src.utils.reproducibility import set_seed


def get_device() -> torch.device:
    """Detect best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cmd_download(args):
    """Download price data."""
    cfg = load_config(args.config)
    setup_logging(cfg.output.log_dir)
    logger = logging.getLogger("spy_predict")

    from src.data.price_loader import download_prices

    df = download_prices(
        ticker=cfg.data.ticker,
        start_date=cfg.data.start_date,
        end_date=cfg.data.end_date,
        raw_dir=cfg.data.raw_dir,
    )
    logger.info(f"Downloaded {len(df)} rows for {cfg.data.ticker}")
    print(f"Shape: {df.shape}")
    print(df.tail())


def cmd_features(args):
    """Build feature pipeline."""
    cfg = load_config(args.config)
    setup_logging(cfg.output.log_dir)
    logger = logging.getLogger("spy_predict")

    from src.features.pipeline import build_features

    df = build_features(cfg)
    logger.info(f"Feature matrix: {df.shape}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"NaN count: {df.isna().sum().sum()}")
    print(df.describe())


def cmd_train(args):
    """Train the model."""
    cfg = load_config(args.config)
    setup_logging(cfg.output.log_dir)
    logger = logging.getLogger("spy_predict")
    set_seed(cfg.seed)
    device = get_device()
    logger.info(f"Using device: {device}")

    from src.data.dataset import TimeSeriesDataset
    from src.features.pipeline import build_features, split_and_scale
    from src.model.cnn_lstm import build_model
    from src.model.trainer import Trainer
    from src.utils.visualization import plot_training_curves

    # Build features and split
    df = build_features(cfg)
    train_df, val_df, test_df, scaler, feature_cols = split_and_scale(
        df, cfg.train.train_ratio, cfg.train.val_ratio
    )

    # Create datasets
    train_dataset = TimeSeriesDataset(
        train_df[feature_cols].values,
        train_df["target"].values,
        lookback=cfg.model.lookback_window,
    )
    val_dataset = TimeSeriesDataset(
        val_df[feature_cols].values,
        val_df["target"].values,
        lookback=cfg.model.lookback_window,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=cfg.train.batch_size, shuffle=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.train.batch_size, shuffle=False
    )

    # Build and train model
    model = build_model(len(feature_cols), cfg.model)
    trainer = Trainer(model, cfg.train, device, checkpoint_dir=cfg.output.model_dir)
    result = trainer.train(train_loader, val_loader)

    logger.info(f"Training complete. Best epoch: {result.best_epoch}, Best val loss: {result.best_val_loss:.6f}")

    # Plot training curves
    plot_training_curves(
        result.train_losses,
        result.val_losses,
        save_path=f"{cfg.output.plot_dir}/training_curves.png",
    )


def cmd_evaluate(args):
    """Evaluate the trained model."""
    cfg = load_config(args.config)
    setup_logging(cfg.output.log_dir)
    logger = logging.getLogger("spy_predict")
    set_seed(cfg.seed)
    device = get_device()

    from pathlib import Path

    from src.data.dataset import TimeSeriesDataset
    from src.evaluation.metrics import compute_all_metrics, print_metrics
    from src.features.pipeline import build_features, split_and_scale
    from src.model.cnn_lstm import CNNLSTMModel
    from src.model.predictor import predict_and_restore
    from src.utils.visualization import plot_predictions, plot_residuals

    # Build features and split
    df = build_features(cfg)
    train_df, val_df, test_df, scaler, feature_cols = split_and_scale(
        df, cfg.train.train_ratio, cfg.train.val_ratio
    )

    # Create test dataset
    test_dataset = TimeSeriesDataset(
        test_df[feature_cols].values,
        test_df["target"].values,
        lookback=cfg.model.lookback_window,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=cfg.train.batch_size, shuffle=False
    )

    # Load model
    checkpoint_path = Path(cfg.output.model_dir) / "best_model.pt"
    if not checkpoint_path.exists():
        logger.error("No checkpoint found. Run 'train' first.")
        sys.exit(1)

    model = CNNLSTMModel(len(feature_cols), cfg.model)
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    # Get base prices for restoration
    lookback = cfg.model.lookback_window
    base_prices = test_df["Close"].values[lookback:]
    actual_deltas = test_df["target"].values[lookback:]

    # Predict
    predicted_deltas, predicted_prices = predict_and_restore(
        model, test_loader, base_prices, device
    )

    # Actual prices
    actual_prices = base_prices + actual_deltas

    # Metrics on deltas
    delta_metrics = compute_all_metrics(actual_deltas, predicted_deltas)
    print_metrics(delta_metrics, prefix="Delta")

    # Metrics on prices
    price_metrics = compute_all_metrics(actual_prices, predicted_prices)
    print_metrics(price_metrics, prefix="Price")

    # Plots
    plot_predictions(
        actual_deltas, predicted_deltas,
        title="Delta: Actual vs Predicted",
        save_path=f"{cfg.output.plot_dir}/delta_predictions.png",
    )
    plot_predictions(
        actual_prices, predicted_prices,
        title="Price: Actual vs Predicted",
        save_path=f"{cfg.output.plot_dir}/price_predictions.png",
    )
    plot_residuals(
        actual_deltas, predicted_deltas,
        save_path=f"{cfg.output.plot_dir}/residuals.png",
    )


def cmd_optimize(args):
    """Run Optuna hyperparameter optimization."""
    cfg = load_config(args.config)
    setup_logging(cfg.output.log_dir)
    logger = logging.getLogger("spy_predict")
    set_seed(cfg.seed)
    device = get_device()

    from src.features.pipeline import build_features, split_and_scale
    from src.optimization.optuna_search import params_to_config, run_optuna_search

    # Build features (use train+val for CV)
    df = build_features(cfg)
    train_df, val_df, test_df, scaler, feature_cols = split_and_scale(
        df, cfg.train.train_ratio, cfg.train.val_ratio
    )

    # Combine train+val for TimeSeriesSplit CV
    import pandas as pd
    train_val = pd.concat([train_df, val_df])
    features = train_val[feature_cols].values
    targets = train_val["target"].values

    best_params = run_optuna_search(
        features, targets, len(feature_cols), cfg, device
    )

    print("\nBest Hyperparameters:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    # Retrain with best params
    logger.info("Retraining with best parameters...")
    best_cfg = params_to_config(best_params, cfg)

    from src.data.dataset import TimeSeriesDataset
    from src.model.cnn_lstm import build_model
    from src.model.trainer import Trainer

    lookback = best_cfg.model.lookback_window
    train_dataset = TimeSeriesDataset(
        train_df[feature_cols].values,
        train_df["target"].values,
        lookback=lookback,
    )
    val_dataset = TimeSeriesDataset(
        val_df[feature_cols].values,
        val_df["target"].values,
        lookback=lookback,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=best_cfg.train.batch_size, shuffle=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=best_cfg.train.batch_size, shuffle=False
    )

    model = build_model(len(feature_cols), best_cfg.model)
    trainer = Trainer(model, best_cfg.train, device, checkpoint_dir=cfg.output.model_dir)
    result = trainer.train(train_loader, val_loader)

    logger.info(f"Retrained with best params. Best val loss: {result.best_val_loss:.6f}")


def cmd_pipeline(args):
    """Run the full end-to-end pipeline."""
    cfg = load_config(args.config)
    setup_logging(cfg.output.log_dir)
    logger = logging.getLogger("spy_predict")
    set_seed(cfg.seed)
    device = get_device()
    logger.info(f"Running full pipeline on device: {device}")

    from src.data.dataset import TimeSeriesDataset
    from src.evaluation.metrics import compute_all_metrics, print_metrics
    from src.features.pipeline import build_features, split_and_scale
    from src.model.cnn_lstm import build_model
    from src.model.predictor import predict_and_restore
    from src.model.trainer import Trainer
    from src.utils.visualization import (
        plot_predictions,
        plot_residuals,
        plot_training_curves,
    )

    # Step 1: Build features
    logger.info("=" * 60)
    logger.info("Step 1: Building features")
    logger.info("=" * 60)
    df = build_features(cfg)

    # Step 2: Split and scale
    logger.info("=" * 60)
    logger.info("Step 2: Splitting and scaling data")
    logger.info("=" * 60)
    train_df, val_df, test_df, scaler, feature_cols = split_and_scale(
        df, cfg.train.train_ratio, cfg.train.val_ratio
    )

    # Step 3: Create datasets
    lookback = cfg.model.lookback_window
    train_dataset = TimeSeriesDataset(
        train_df[feature_cols].values,
        train_df["target"].values,
        lookback=lookback,
    )
    val_dataset = TimeSeriesDataset(
        val_df[feature_cols].values,
        val_df["target"].values,
        lookback=lookback,
    )
    test_dataset = TimeSeriesDataset(
        test_df[feature_cols].values,
        test_df["target"].values,
        lookback=lookback,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=cfg.train.batch_size, shuffle=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.train.batch_size, shuffle=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=cfg.train.batch_size, shuffle=False
    )

    # Step 4: Train
    logger.info("=" * 60)
    logger.info("Step 3: Training model")
    logger.info("=" * 60)
    model = build_model(len(feature_cols), cfg.model)
    trainer = Trainer(model, cfg.train, device, checkpoint_dir=cfg.output.model_dir)
    result = trainer.train(train_loader, val_loader)

    plot_training_curves(
        result.train_losses,
        result.val_losses,
        save_path=f"{cfg.output.plot_dir}/training_curves.png",
    )

    # Step 5: Evaluate
    logger.info("=" * 60)
    logger.info("Step 4: Evaluating on test set")
    logger.info("=" * 60)
    base_prices = test_df["Close"].values[lookback:]
    actual_deltas = test_df["target"].values[lookback:]

    predicted_deltas, predicted_prices = predict_and_restore(
        model, test_loader, base_prices, device
    )

    actual_prices = base_prices + actual_deltas

    delta_metrics = compute_all_metrics(actual_deltas, predicted_deltas)
    price_metrics = compute_all_metrics(actual_prices, predicted_prices)

    print_metrics(delta_metrics, prefix="Delta")
    print_metrics(price_metrics, prefix="Price")

    # Plots
    plot_predictions(
        actual_deltas, predicted_deltas,
        title="Delta: Actual vs Predicted",
        save_path=f"{cfg.output.plot_dir}/delta_predictions.png",
    )
    plot_predictions(
        actual_prices, predicted_prices,
        title="Price: Actual vs Predicted",
        save_path=f"{cfg.output.plot_dir}/price_predictions.png",
    )
    plot_residuals(
        actual_deltas, predicted_deltas,
        save_path=f"{cfg.output.plot_dir}/residuals.png",
    )

    logger.info("Pipeline complete!")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="SPY Price Prediction Pipeline with Buffett Letter Features"
    )
    parser.add_argument(
        "--config", "-c",
        default="config/default.yaml",
        help="Path to config YAML file",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("download", help="Download price data")
    subparsers.add_parser("features", help="Build feature pipeline")
    subparsers.add_parser("train", help="Train the model")
    subparsers.add_parser("evaluate", help="Evaluate the trained model")
    subparsers.add_parser("optimize", help="Run Optuna HPO")
    subparsers.add_parser("pipeline", help="Run full end-to-end pipeline")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    commands = {
        "download": cmd_download,
        "features": cmd_features,
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "optimize": cmd_optimize,
        "pipeline": cmd_pipeline,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()
