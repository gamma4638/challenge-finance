"""Differencing transformation for target variable."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger("spy_predict")


def create_diff_target(
    df: pd.DataFrame,
    horizon: int = 5,
    price_col: str = "Close",
) -> pd.DataFrame:
    """Create differenced target: target_t = Close[t+h] - Close[t].

    This transforms the prediction problem from absolute price levels
    (non-stationary) to price changes (approximately stationary).

    Args:
        df: DataFrame with price data.
        horizon: Number of days ahead to predict.
        price_col: Column name for the price to difference.

    Returns:
        DataFrame with 'target' column added and last `horizon` rows removed.
    """
    df = df.copy()
    df["target"] = df[price_col].shift(-horizon) - df[price_col]

    # Remove rows where target is NaN (last `horizon` rows)
    n_before = len(df)
    df = df.dropna(subset=["target"])
    n_after = len(df)

    logger.info(
        f"Created diff target (horizon={horizon}): "
        f"{n_before} -> {n_after} rows ({n_before - n_after} dropped)"
    )

    return df


def restore_prices(
    predicted_deltas: np.ndarray,
    base_prices: np.ndarray,
) -> np.ndarray:
    """Restore absolute prices from predicted deltas.

    predicted_price = base_price + predicted_delta

    Each prediction is independent (no error accumulation).

    Args:
        predicted_deltas: Model's predicted price changes.
        base_prices: The Close price at prediction time (Close[t]).

    Returns:
        Predicted absolute prices.
    """
    return base_prices + predicted_deltas
