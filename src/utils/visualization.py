"""Visualization utilities for predictions, training curves, and residuals."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_predictions(
    actual: np.ndarray,
    predicted: np.ndarray,
    title: str = "Actual vs Predicted",
    save_path: str | None = None,
) -> None:
    """Plot actual vs predicted values."""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(actual, label="Actual", alpha=0.8)
    ax.plot(predicted, label="Predicted", alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


def plot_training_curves(
    train_losses: list[float],
    val_losses: list[float],
    title: str = "Training & Validation Loss",
    save_path: str | None = None,
) -> None:
    """Plot training and validation loss curves."""
    fig, ax = plt.subplots(figsize=(10, 5))
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, label="Train Loss")
    ax.plot(epochs, val_losses, label="Val Loss")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (MSE)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


def plot_residuals(
    actual: np.ndarray,
    predicted: np.ndarray,
    title: str = "Residual Distribution",
    save_path: str | None = None,
) -> None:
    """Plot residual distribution histogram."""
    residuals = actual - predicted
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    axes[0].hist(residuals, bins=50, edgecolor="black", alpha=0.7)
    axes[0].axvline(0, color="red", linestyle="--", alpha=0.8)
    axes[0].set_title(f"{title} - Histogram")
    axes[0].set_xlabel("Residual")
    axes[0].set_ylabel("Count")

    # Residuals over time
    axes[1].scatter(range(len(residuals)), residuals, alpha=0.4, s=5)
    axes[1].axhline(0, color="red", linestyle="--", alpha=0.8)
    axes[1].set_title(f"{title} - Over Time")
    axes[1].set_xlabel("Time Step")
    axes[1].set_ylabel("Residual")

    for ax in axes:
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()
