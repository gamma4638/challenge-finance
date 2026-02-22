"""Feature pipeline orchestration: load -> indicators -> text merge -> differencing."""

import logging

import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import Config
from src.data.price_loader import download_prices
from src.data.text_features import FEATURE_NAMES, extract_text_features
from src.data.text_loader import load_buffett_letters
from src.features.differencing import create_diff_target
from src.features.technical import compute_technical_indicators

logger = logging.getLogger("spy_predict")


def build_features(cfg: Config) -> pd.DataFrame:
    """Full feature pipeline: prices -> technical indicators -> text features -> target.

    Returns a clean DataFrame with all features and the 'target' column, no NaN values.
    """
    # Step 1: Load price data
    df = download_prices(
        ticker=cfg.data.ticker,
        start_date=cfg.data.start_date,
        end_date=cfg.data.end_date,
        raw_dir=cfg.data.raw_dir,
    )
    logger.info(f"Price data: {df.shape[0]} rows, {df.columns.tolist()}")

    # Step 2: Compute technical indicators
    df = compute_technical_indicators(df, cfg.features.technical)

    # Step 3: Load and merge text features (year-level -> daily)
    if cfg.features.use_text:
        letters = load_buffett_letters(cfg.features.text.dataset_name)
        text_features = extract_text_features(
            letters,
            model=cfg.features.text.model,
            cache_file=cfg.features.text.cache_file,
        )
        df = _merge_text_features(df, text_features)
    else:
        logger.info("Skipping text features (use_text=False)")

    # Step 4: Create differenced target
    df = create_diff_target(df, horizon=cfg.features.prediction_horizon)

    # Step 5: Drop NaN rows (from rolling indicator warmup)
    n_before = len(df)
    df = df.dropna()
    n_after = len(df)
    logger.info(f"After NaN removal: {n_before} -> {n_after} rows")

    logger.info(f"Final feature matrix: {df.shape} | Columns: {df.columns.tolist()}")

    return df


def _merge_text_features(
    df: pd.DataFrame,
    text_features: dict[int, dict[str, float]],
) -> pd.DataFrame:
    """Merge year-level text features into daily price data.

    Each year's text features are treated as constants for all trading days
    in that year. This gives the model a "regime context" signal.
    """
    df = df.copy()

    # Add year column for merging
    df["_year"] = df.index.year

    # Create text feature columns
    for feat in FEATURE_NAMES:
        df[f"text_{feat}"] = df["_year"].map(
            {year: scores.get(feat, 0.0) for year, scores in text_features.items()}
        )
        # Fill years not in text_features with 0 (neutral)
        df[f"text_{feat}"] = df[f"text_{feat}"].fillna(0.0)

    df = df.drop(columns=["_year"])
    logger.info(f"Merged {len(FEATURE_NAMES)} text features by year")

    return df


def split_and_scale(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler, list[str]]:
    """Chronological train/val/test split with scaling.

    IMPORTANT: Scaler is fit ONLY on training data to prevent data leakage.

    Returns:
        (train_df, val_df, test_df, scaler, feature_columns)
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    logger.info(
        f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )

    # Feature columns = everything except target and raw OHLCV
    exclude_cols = {"Open", "High", "Low", "Close", "Volume", "target"}
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    # Fit scaler on train only
    scaler = StandardScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    val_df[feature_cols] = scaler.transform(val_df[feature_cols])
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])

    logger.info(f"Scaled {len(feature_cols)} features (fit on train only)")

    return train_df, val_df, test_df, scaler, feature_cols
