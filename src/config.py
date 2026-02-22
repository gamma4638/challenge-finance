"""YAML config loading with dataclass validation."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, get_type_hints

import yaml


@dataclass
class TechnicalConfig:
    sma_windows: list[int] = field(default_factory=lambda: [20, 50])
    ema_spans: list[int] = field(default_factory=lambda: [12, 26])
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bollinger_window: int = 20
    bollinger_std: int = 2
    atr_period: int = 14
    volume_sma_window: int = 20


@dataclass
class TextConfig:
    model: str = "claude-sonnet-4-20250514"
    cache_file: str = "data/cache/text_features.json"
    dataset_name: str = "akoksal/LongForm"


@dataclass
class FeaturesConfig:
    technical: TechnicalConfig = field(default_factory=TechnicalConfig)
    text: TextConfig = field(default_factory=TextConfig)
    use_text: bool = True
    prediction_horizon: int = 5


@dataclass
class DataConfig:
    ticker: str = "SPY"
    start_date: str = "2015-01-01"
    end_date: Optional[str] = None
    raw_dir: str = "data/raw"
    cache_dir: str = "data/cache"


@dataclass
class CNNConfig:
    num_blocks: int = 2
    filters: list[int] = field(default_factory=lambda: [64, 128])
    kernel_sizes: list[int] = field(default_factory=lambda: [3, 3])
    pool_size: int = 2


@dataclass
class LSTMConfig:
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.3


@dataclass
class FCConfig:
    hidden_size: int = 64
    dropout: float = 0.3


@dataclass
class ModelConfig:
    lookback_window: int = 60
    cnn: CNNConfig = field(default_factory=CNNConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    fc: FCConfig = field(default_factory=FCConfig)


@dataclass
class SchedulerConfig:
    type: str = "ReduceLROnPlateau"
    factor: float = 0.5
    patience: int = 7


@dataclass
class TrainConfig:
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    max_epochs: int = 200
    patience: int = 15
    grad_clip: float = 1.0
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)


@dataclass
class PrunerConfig:
    type: str = "MedianPruner"
    n_startup_trials: int = 5
    n_warmup_steps: int = 10


@dataclass
class OptunaConfig:
    n_trials: int = 50
    timeout: int = 3600
    n_cv_splits: int = 5
    pruner: PrunerConfig = field(default_factory=PrunerConfig)


@dataclass
class OutputConfig:
    model_dir: str = "outputs/models"
    log_dir: str = "outputs/logs"
    optuna_dir: str = "outputs/optuna"
    plot_dir: str = "outputs/plots"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    optuna: OptunaConfig = field(default_factory=OptunaConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    seed: int = 42


# Map of all dataclass types used in config for safe type resolution
_DATACLASS_REGISTRY: dict[str, type] = {
    cls.__name__: cls
    for cls in [
        TechnicalConfig, TextConfig, FeaturesConfig, DataConfig,
        CNNConfig, LSTMConfig, FCConfig, ModelConfig,
        SchedulerConfig, TrainConfig, PrunerConfig, OptunaConfig,
        OutputConfig, Config,
    ]
}


def _dict_to_dataclass(cls, data: dict):
    """Recursively convert a dict to a nested dataclass."""
    if data is None:
        return cls()

    # Use get_type_hints to resolve forward references safely
    try:
        resolved_hints = get_type_hints(cls)
    except Exception:
        resolved_hints = {f.name: f.type for f in dataclasses.fields(cls)}

    kwargs = {}
    valid_fields = {f.name for f in dataclasses.fields(cls)}

    for key, value in data.items():
        if key not in valid_fields:
            continue

        ft = resolved_hints.get(key)

        # Check if field type is a dataclass (handles both resolved types and strings)
        target_cls = None
        if isinstance(ft, type) and dataclasses.is_dataclass(ft):
            target_cls = ft
        elif isinstance(ft, str) and ft in _DATACLASS_REGISTRY:
            target_cls = _DATACLASS_REGISTRY[ft]

        if target_cls is not None and isinstance(value, dict):
            kwargs[key] = _dict_to_dataclass(target_cls, value)
        else:
            kwargs[key] = value

    return cls(**kwargs)


def load_config(path: str | Path = "config/default.yaml") -> Config:
    """Load config from YAML file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path) as f:
        raw = yaml.safe_load(f)

    return _dict_to_dataclass(Config, raw or {})
