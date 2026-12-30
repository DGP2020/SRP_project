"""PyTorch LSTM physics-residual model architecture for AWG water yield prediction."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class AWGPhysicsResidualLSTM(nn.Module):
    """
    Sequence-to-one LSTM regressor predicting the physics residual Δy (L/h)
    from a causal window of atmospheric and machine operating states.
    """

    def __init__(
        self,
        input_size: int = 13,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)

        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(self.hidden_size)
        self.head = nn.Sequential(
            nn.Linear(self.hidden_size, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Accepts (batch, seq_len, input_size) for any seq_len >= 1 and returns (batch,)."""
        out, _ = self.lstm(x)
        last_hidden = self.norm(out[:, -1, :])
        return self.head(last_hidden).squeeze(-1)


def standardize_sequences(
    seq_arr: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Standardize a 3D sequence array (N, T, F) using training feature mean and std."""
    arr = np.asarray(seq_arr, dtype=np.float32)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, -1)
    std_arr = np.maximum(np.asarray(std, dtype=np.float32), 1e-6).reshape(1, 1, -1)
    return (arr - mean_arr) / std_arr
