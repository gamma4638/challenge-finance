"""Technical indicator computation (14 indicators)."""

import logging

import numpy as np
import pandas as pd

from src.config import TechnicalConfig

logger = logging.getLogger("spy_predict")


def compute_technical_indicators(
    df: pd.DataFrame,
    cfg: TechnicalConfig,
) -> pd.DataFrame:
    """Compute all technical indicators and append to DataFrame.

    Input DataFrame must have: Open, High, Low, Close, Volume columns.
    Returns a copy with new indicator columns added.
    """
    df = df.copy()

    # 1-2. Simple Moving Averages
    for w in cfg.sma_windows:
        df[f"SMA_{w}"] = df["Close"].rolling(window=w).mean()

    # 3-4. Exponential Moving Averages
    for span in cfg.ema_spans:
        df[f"EMA_{span}"] = df["Close"].ewm(span=span, adjust=False).mean()

    # 5. RSI (Relative Strength Index)
    df["RSI"] = _compute_rsi(df["Close"], cfg.rsi_period)

    # 6-8. MACD, Signal, Histogram
    ema_fast = df["Close"].ewm(span=cfg.macd_fast, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=cfg.macd_slow, adjust=False).mean()
    df["MACD"] = ema_fast - ema_slow
    df["MACD_Signal"] = df["MACD"].ewm(span=cfg.macd_signal, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # 9-11. Bollinger Bands
    sma_bb = df["Close"].rolling(window=cfg.bollinger_window).mean()
    std_bb = df["Close"].rolling(window=cfg.bollinger_window).std()
    df["BB_Upper"] = sma_bb + cfg.bollinger_std * std_bb
    df["BB_Lower"] = sma_bb - cfg.bollinger_std * std_bb
    # Bollinger %B: position within bands
    df["BB_Pct"] = (df["Close"] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"])

    # 12. ATR (Average True Range)
    df["ATR"] = _compute_atr(df, cfg.atr_period)

    # 13. OBV (On-Balance Volume)
    df["OBV"] = _compute_obv(df)

    # 14. Volume SMA
    df["Volume_SMA"] = df["Volume"].rolling(window=cfg.volume_sma_window).mean()

    n_indicators = sum(
        1 for c in df.columns if c not in ["Open", "High", "Low", "Close", "Volume"]
    )
    logger.info(f"Computed {n_indicators} technical indicators")

    return df


def _compute_rsi(close: pd.Series, period: int) -> pd.Series:
    """Compute RSI using exponential moving average method."""
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)

    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _compute_atr(df: pd.DataFrame, period: int) -> pd.Series:
    """Compute Average True Range."""
    high_low = df["High"] - df["Low"]
    high_close_prev = (df["High"] - df["Close"].shift(1)).abs()
    low_close_prev = (df["Low"] - df["Close"].shift(1)).abs()

    true_range = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
    atr = true_range.rolling(window=period).mean()
    return atr


def _compute_obv(df: pd.DataFrame) -> pd.Series:
    """Compute On-Balance Volume."""
    direction = np.sign(df["Close"].diff())
    obv = (direction * df["Volume"]).fillna(0).cumsum()
    return obv
