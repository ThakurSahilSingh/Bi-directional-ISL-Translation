"""
PyTorch Dataset + CNN-BiLSTM-Attention model definition for ISL recognition.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


# ── Dataset ──────────────────────────────────────────────────────────────────
class ISLDataset(Dataset):
    """
    Expects pre-processed numpy arrays:
      X : (N, seq_len, 258)   landmark sequences
      y : (N,)                 string labels

    Labels not present in *label_map* are silently dropped so that a
    validation split containing unseen classes does not crash training.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, label_map: dict | None = None):
        if label_map is None:
            unique = sorted(set(y))
            self.label_map = {lbl: idx for idx, lbl in enumerate(unique)}
        else:
            self.label_map = label_map

        # ── Filter out samples whose label is not in label_map ────────────────
        valid_mask = np.array([lbl in self.label_map for lbl in y])
        n_dropped = int((~valid_mask).sum())
        if n_dropped:
            import warnings
            warnings.warn(
                f"ISLDataset: dropped {n_dropped} sample(s) with unseen labels.",
                UserWarning,
                stacklevel=2,
            )

        X_valid = X[valid_mask]
        y_valid = y[valid_mask]

        self.X = torch.tensor(X_valid, dtype=torch.float32)
        self.y = torch.tensor(
            [self.label_map[lbl] for lbl in y_valid], dtype=torch.long
        )
        self.num_classes   = len(self.label_map)
        self.inv_label_map = {v: k for k, v in self.label_map.items()}

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]

    def __repr__(self) -> str:
        return (
            f"ISLDataset(samples={len(self)}, "
            f"classes={self.num_classes}, "
            f"seq_len={self.X.shape[1]}, "
            f"feature_dim={self.X.shape[2]})"
        )


# ── Model ────────────────────────────────────────────────────────────────────
class SignLanguageCNNLSTM(nn.Module):
    """
    1-D CNN for per-frame spatial features  →  bidirectional LSTM for
    temporal modelling  →  Attention pooling  →  FC classifier.

    Architecture:
        Input  (B, T, 258)
        ↓ permute → CNN → MaxPool  →  (B, T//2, cnn_channels)
        ↓ BiLSTM                   →  (B, T//2, hidden*2)
        ↓ Attention pool           →  (B, hidden*2)
        ↓ FC + Dropout             →  (B, num_classes)
    """

    def __init__(
        self,
        input_dim: int   = 258,
        cnn_channels: int = 128,
        hidden_dim: int  = 128,
        num_layers: int  = 2,
        num_classes: int = 30,
        dropout: float   = 0.3,
    ):
        super().__init__()
        self.input_dim   = input_dim
        self.cnn_channels = cnn_channels
        self.hidden_dim  = hidden_dim
        self.num_layers  = num_layers
        self.num_classes = num_classes

        # ── 1-D CNN block ─────────────────────────────────────────────────────
        self.cnn = nn.Sequential(
            nn.Conv1d(input_dim, cnn_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout),
        )

        # ── Bidirectional LSTM ────────────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

        # ── Attention pooling (learned) ───────────────────────────────────────
        self.attention = nn.Linear(hidden_dim * 2, 1)

        # ── Classifier ────────────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            logits: (batch, num_classes)
        """
        # CNN expects (batch, channels, seq_len)
        x = x.permute(0, 2, 1)
        x = self.cnn(x)

        # LSTM expects (batch, seq_len, features)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)          # (B, T//2, hidden*2)

        # Attention pooling
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)   # (B, T, 1)
        context = (lstm_out * attn_weights).sum(dim=1)                  # (B, hidden*2)

        return self.classifier(context)

    def __repr__(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return (
            f"SignLanguageCNNLSTM("
            f"input={self.input_dim}, cnn={self.cnn_channels}, "
            f"hidden={self.hidden_dim}, layers={self.num_layers}, "
            f"classes={self.num_classes}, "
            f"params={total:,} total / {train:,} trainable)"
        )

