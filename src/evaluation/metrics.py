"""Evaluation metrics for regression predictions."""

import numpy as np


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(actual - predicted)))


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Percentage Error.

    Guards against division by zero by filtering near-zero actuals.
    """
    mask = np.abs(actual) > 1e-8
    if not mask.any():
        return float("inf")
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def directional_accuracy(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Percentage of correct direction predictions.

    For differenced targets, checks if predicted and actual deltas
    have the same sign (both positive or both negative).
    """
    correct = np.sign(actual) == np.sign(predicted)
    return float(np.mean(correct) * 100)


def compute_all_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    """Compute all metrics and return as a dict."""
    return {
        "RMSE": rmse(actual, predicted),
        "MAE": mae(actual, predicted),
        "MAPE": mape(actual, predicted),
        "DirectionalAccuracy": directional_accuracy(actual, predicted),
    }


def print_metrics(metrics: dict[str, float], prefix: str = "") -> None:
    """Pretty-print metrics."""
    header = f"{prefix} Metrics" if prefix else "Metrics"
    print(f"\n{'=' * 40}")
    print(f"  {header}")
    print(f"{'=' * 40}")
    for name, value in metrics.items():
        if name == "DirectionalAccuracy":
            print(f"  {name}: {value:.2f}%")
        elif name == "MAPE":
            print(f"  {name}: {value:.2f}%")
        else:
            print(f"  {name}: {value:.6f}")
    print(f"{'=' * 40}\n")
