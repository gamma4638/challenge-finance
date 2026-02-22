"""CNN+LSTM hybrid model for time series prediction."""

import torch
import torch.nn as nn

from src.config import ModelConfig


class CNNLSTMModel(nn.Module):
    """Hybrid CNN+LSTM model for time series regression.

    Architecture:
        Input (batch, window, features)
         -> permute -> Conv1d blocks (BatchNorm, ReLU, MaxPool)
         -> permute -> LSTM (multi-layer, dropout)
         -> h_n[-1] -> FC head (Linear, ReLU, Dropout) -> scalar

    The CNN extracts local temporal patterns (short-term motifs),
    while the LSTM captures sequential dependencies between them.
    """

    def __init__(self, n_features: int, cfg: ModelConfig):
        super().__init__()

        self.cfg = cfg

        # --- CNN Blocks ---
        cnn_layers = []
        in_channels = n_features

        for i in range(cfg.cnn.num_blocks):
            out_channels = cfg.cnn.filters[i]
            kernel_size = cfg.cnn.kernel_sizes[i]

            cnn_layers.extend([
                nn.Conv1d(
                    in_channels, out_channels,
                    kernel_size=kernel_size, padding="same",
                ),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=cfg.cnn.pool_size),
            ])
            in_channels = out_channels

        self.cnn = nn.Sequential(*cnn_layers)

        # --- LSTM ---
        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=cfg.lstm.hidden_size,
            num_layers=cfg.lstm.num_layers,
            dropout=cfg.lstm.dropout if cfg.lstm.num_layers > 1 else 0.0,
            batch_first=True,
        )

        # --- FC Head ---
        self.fc = nn.Sequential(
            nn.Linear(cfg.lstm.hidden_size, cfg.fc.hidden_size),
            nn.ReLU(),
            nn.Dropout(cfg.fc.dropout),
            nn.Linear(cfg.fc.hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, window, features).

        Returns:
            Predictions of shape (batch,).
        """
        # (batch, window, features) -> (batch, features, window) for Conv1d
        x = x.permute(0, 2, 1)

        # CNN: extract local patterns
        x = self.cnn(x)

        # (batch, channels, seq_len) -> (batch, seq_len, channels) for LSTM
        x = x.permute(0, 2, 1)

        # LSTM: capture sequential dependencies
        _, (h_n, _) = self.lstm(x)

        # Use last layer's final hidden state
        out = h_n[-1]  # (batch, hidden_size)

        # FC head: map to scalar
        out = self.fc(out).squeeze(-1)  # (batch,)

        return out


def build_model(n_features: int, cfg: ModelConfig) -> CNNLSTMModel:
    """Factory function to create a CNN+LSTM model."""
    model = CNNLSTMModel(n_features, cfg)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {total_params:,} total params, {trainable_params:,} trainable")
    return model
