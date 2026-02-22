"""Inference and price restoration from predicted deltas."""

import logging

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.features.differencing import restore_prices

logger = logging.getLogger("spy_predict")


def run_prediction(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Run inference on a DataLoader, returning predicted deltas.

    Args:
        model: Trained model.
        loader: DataLoader (should NOT shuffle).
        device: Torch device.

    Returns:
        Array of predicted delta values.
    """
    model.eval()
    all_preds = []

    with torch.no_grad():
        for x_batch, _ in loader:
            x_batch = x_batch.to(device)
            preds = model(x_batch)
            all_preds.append(preds.cpu().numpy())

    return np.concatenate(all_preds)


def predict_and_restore(
    model: nn.Module,
    loader: DataLoader,
    base_prices: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run predictions and restore to absolute prices.

    Args:
        model: Trained model.
        loader: DataLoader.
        base_prices: Close prices at time of prediction (Close[t]).
        device: Torch device.

    Returns:
        (predicted_deltas, predicted_prices) tuple.
    """
    predicted_deltas = run_prediction(model, loader, device)

    assert len(predicted_deltas) == len(base_prices), (
        f"Mismatch: {len(predicted_deltas)} predictions vs {len(base_prices)} base prices"
    )

    predicted_prices = restore_prices(predicted_deltas, base_prices)

    logger.info(
        f"Predictions: {len(predicted_deltas)} samples, "
        f"delta range=[{predicted_deltas.min():.2f}, {predicted_deltas.max():.2f}]"
    )

    return predicted_deltas, predicted_prices
