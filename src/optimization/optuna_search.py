"""Optuna hyperparameter optimization with TimeSeriesSplit CV."""

import logging
from pathlib import Path

import numpy as np
import optuna
import torch
from sklearn.model_selection import TimeSeriesSplit
from torch.utils.data import DataLoader

from src.config import (
    CNNConfig,
    Config,
    FCConfig,
    LSTMConfig,
    ModelConfig,
    OptunaConfig,
    TrainConfig,
)
from src.data.dataset import TimeSeriesDataset
from src.model.cnn_lstm import CNNLSTMModel
from src.model.trainer import Trainer

logger = logging.getLogger("spy_predict")


def _create_objective(
    features: np.ndarray,
    targets: np.ndarray,
    n_features: int,
    base_train_cfg: TrainConfig,
    optuna_cfg: OptunaConfig,
    device: torch.device,
):
    """Create an Optuna objective function with TimeSeriesSplit CV."""

    def objective(trial: optuna.Trial) -> float:
        # --- Sample hyperparameters ---
        lookback = trial.suggest_int("lookback", 20, 120, step=10)
        n_cnn_blocks = trial.suggest_int("n_cnn_blocks", 1, 3)
        cnn_filters = [
            trial.suggest_categorical(f"cnn_filter_{i}", [32, 64, 128, 256])
            for i in range(n_cnn_blocks)
        ]
        cnn_kernels = [
            trial.suggest_int(f"cnn_kernel_{i}", 2, 5)
            for i in range(n_cnn_blocks)
        ]
        lstm_hidden = trial.suggest_categorical("lstm_hidden", [64, 128, 256])
        lstm_layers = trial.suggest_int("lstm_layers", 1, 3)
        lstm_dropout = trial.suggest_float("lstm_dropout", 0.1, 0.5)
        fc_hidden = trial.suggest_categorical("fc_hidden", [32, 64, 128])
        fc_dropout = trial.suggest_float("fc_dropout", 0.1, 0.5)
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

        # Build config from sampled params
        model_cfg = ModelConfig(
            lookback_window=lookback,
            cnn=CNNConfig(
                num_blocks=n_cnn_blocks,
                filters=cnn_filters,
                kernel_sizes=cnn_kernels,
                pool_size=2,
            ),
            lstm=LSTMConfig(
                hidden_size=lstm_hidden,
                num_layers=lstm_layers,
                dropout=lstm_dropout,
            ),
            fc=FCConfig(
                hidden_size=fc_hidden,
                dropout=fc_dropout,
            ),
        )

        train_cfg = TrainConfig(
            batch_size=batch_size,
            learning_rate=lr,
            weight_decay=base_train_cfg.weight_decay,
            max_epochs=50,  # Reduced for HPO speed
            patience=10,
            grad_clip=base_train_cfg.grad_clip,
            train_ratio=base_train_cfg.train_ratio,
            val_ratio=base_train_cfg.val_ratio,
            test_ratio=base_train_cfg.test_ratio,
            scheduler=base_train_cfg.scheduler,
        )

        # --- TimeSeriesSplit CV ---
        tscv = TimeSeriesSplit(n_splits=optuna_cfg.n_cv_splits)
        cv_losses = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(features)):
            # Ensure enough data for lookback
            if len(train_idx) <= lookback or len(val_idx) <= lookback:
                continue

            train_dataset = TimeSeriesDataset(
                features[train_idx], targets[train_idx], lookback=lookback
            )
            val_dataset = TimeSeriesDataset(
                features[val_idx], targets[val_idx], lookback=lookback
            )

            if len(train_dataset) == 0 or len(val_dataset) == 0:
                continue

            train_loader = DataLoader(
                train_dataset, batch_size=batch_size, shuffle=False
            )
            val_loader = DataLoader(
                val_dataset, batch_size=batch_size, shuffle=False
            )

            model = CNNLSTMModel(n_features, model_cfg).to(device)
            trainer = Trainer(model, train_cfg, device, checkpoint_dir="outputs/optuna")
            result = trainer.train(train_loader, val_loader, trial=trial)
            cv_losses.append(result.best_val_loss)

        if not cv_losses:
            return float("inf")

        mean_loss = float(np.mean(cv_losses))
        logger.info(f"Trial {trial.number}: mean CV loss = {mean_loss:.6f}")
        return mean_loss

    return objective


def run_optuna_search(
    features: np.ndarray,
    targets: np.ndarray,
    n_features: int,
    cfg: Config,
    device: torch.device,
) -> dict:
    """Run Optuna hyperparameter search.

    Args:
        features: Scaled feature matrix (train portion only).
        targets: Target vector.
        n_features: Number of feature columns.
        cfg: Full config.
        device: Torch device.

    Returns:
        Dict of best hyperparameters.
    """
    optuna_dir = Path(cfg.output.optuna_dir)
    optuna_dir.mkdir(parents=True, exist_ok=True)

    # Create study with pruner
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=cfg.optuna.pruner.n_startup_trials,
        n_warmup_steps=cfg.optuna.pruner.n_warmup_steps,
    )

    study = optuna.create_study(
        direction="minimize",
        pruner=pruner,
        study_name="spy_cnn_lstm",
        storage=f"sqlite:///{optuna_dir / 'optuna.db'}",
        load_if_exists=True,
    )

    objective = _create_objective(
        features, targets, n_features, cfg.train, cfg.optuna, device
    )

    study.optimize(
        objective,
        n_trials=cfg.optuna.n_trials,
        timeout=cfg.optuna.timeout,
    )

    best = study.best_params
    logger.info(f"Best trial: {study.best_trial.number}")
    logger.info(f"Best val loss: {study.best_value:.6f}")
    logger.info(f"Best params: {best}")

    return best


def params_to_config(best_params: dict, base_cfg: Config) -> Config:
    """Convert Optuna best_params dict back into a Config object."""
    import copy
    cfg = copy.deepcopy(base_cfg)

    n_blocks = best_params["n_cnn_blocks"]
    cfg.model.lookback_window = best_params["lookback"]
    cfg.model.cnn.num_blocks = n_blocks
    cfg.model.cnn.filters = [best_params[f"cnn_filter_{i}"] for i in range(n_blocks)]
    cfg.model.cnn.kernel_sizes = [best_params[f"cnn_kernel_{i}"] for i in range(n_blocks)]
    cfg.model.lstm.hidden_size = best_params["lstm_hidden"]
    cfg.model.lstm.num_layers = best_params["lstm_layers"]
    cfg.model.lstm.dropout = best_params["lstm_dropout"]
    cfg.model.fc.hidden_size = best_params["fc_hidden"]
    cfg.model.fc.dropout = best_params["fc_dropout"]
    cfg.train.learning_rate = best_params["lr"]
    cfg.train.batch_size = best_params["batch_size"]

    return cfg
