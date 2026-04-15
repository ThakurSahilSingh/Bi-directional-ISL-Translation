"""
Model service — loads the PyTorch CNN + LSTM model and runs inference.

Uses the same SignLanguageCNNLSTM architecture defined in ml/models/sign_model.py
so that weights trained by the ML pipeline load cleanly here.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from loguru import logger

# Allow importing from ml/ when running inside Docker or locally
_ML_ROOT = Path(__file__).resolve().parents[3] / "ml"
if str(_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(_ML_ROOT))

try:
    from models.sign_model import SignLanguageCNNLSTM  # type: ignore
    logger.info("Imported SignLanguageCNNLSTM from ml/models/sign_model.py")
except ImportError:
    logger.warning("ml/models not on path — defining inline fallback model")
    import torch.nn as nn

    class SignLanguageCNNLSTM(nn.Module):  # type: ignore
        """Inline fallback — identical architecture to ml/models/sign_model.py."""

        def __init__(self, input_dim=258, cnn_channels=128, hidden_dim=128,
                     num_layers=2, num_classes=30, dropout=0.3):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv1d(input_dim, cnn_channels, 3, padding=1),
                nn.BatchNorm1d(cnn_channels), nn.ReLU(),
                nn.Conv1d(cnn_channels, cnn_channels, 3, padding=1),
                nn.BatchNorm1d(cnn_channels), nn.ReLU(),
                nn.MaxPool1d(2), nn.Dropout(dropout),
            )
            self.lstm = nn.LSTM(cnn_channels, hidden_dim, num_layers,
                                batch_first=True,
                                dropout=dropout if num_layers > 1 else 0.0,
                                bidirectional=True)
            self.attention = nn.Linear(hidden_dim * 2, 1)
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim * 2, 64), nn.ReLU(),
                nn.Dropout(dropout), nn.Linear(64, num_classes),
            )

        def forward(self, x):
            x = x.permute(0, 2, 1)
            x = self.cnn(x)
            x = x.permute(0, 2, 1)
            lstm_out, _ = self.lstm(x)
            attn = torch.softmax(self.attention(lstm_out), dim=1)
            ctx = (lstm_out * attn).sum(dim=1)
            return self.classifier(ctx)


# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_DIR = _ML_ROOT / "models"
WEIGHTS_FILE = MODEL_DIR / "sign_model.pth"
LABEL_MAP_FILE = MODEL_DIR / "label_map.npy"

# ── Default labels (used when label_map.npy is absent) ───────────────────────
DEFAULT_LABELS: List[str] = [
    "hello", "thank you", "please", "sorry", "yes", "no",
    "help", "good", "bad", "name", "what", "how",
    "where", "when", "who", "my", "your", "come",
    "go", "eat", "drink", "sleep", "morning", "night",
    "friend", "family", "school", "teacher", "student", "learn",
]


class ModelService:
    """Manages model lifecycle and inference."""

    def __init__(self):
        self.model: SignLanguageCNNLSTM | None = None
        self.labels: List[str] = list(DEFAULT_LABELS)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._loaded = False

    # ── Loading ───────────────────────────────────────────────────────────────
    def load_models(self) -> None:
        """Load label map + model weights.  Safe to call multiple times."""
        # Label map
        if LABEL_MAP_FILE.exists():
            self.labels = list(np.load(str(LABEL_MAP_FILE), allow_pickle=True))
            logger.info(f"Loaded label map: {len(self.labels)} classes")
        else:
            logger.warning("label_map.npy not found — using built-in default labels")

        num_classes = len(self.labels)

        # Model
        self.model = SignLanguageCNNLSTM(
            input_dim=258,
            cnn_channels=128,
            hidden_dim=128,
            num_layers=2,
            num_classes=num_classes,
            dropout=0.3,
        ).to(self.device)

        if WEIGHTS_FILE.exists():
            # weights_only=True avoids arbitrary code execution (security best-practice)
            state_dict = torch.load(
                str(WEIGHTS_FILE),
                map_location=self.device,
                weights_only=True,
            )
            self.model.load_state_dict(state_dict)
            logger.info(f"Loaded weights from {WEIGHTS_FILE}")
        else:
            logger.warning("sign_model.pth not found — running in demo/random-init mode")

        self.model.eval()
        self._loaded = True
        logger.info(f"ModelService ready  device={self.device}  classes={num_classes}")

    # ── Inference ─────────────────────────────────────────────────────────────
    @torch.no_grad()
    def predict_sign(
        self,
        sequence: np.ndarray,
        top_k: int = 5,
    ) -> Tuple[str, float, List[Tuple[str, float]]]:
        """
        Run inference on a landmark sequence.

        Parameters
        ----------
        sequence : np.ndarray  shape (seq_len, 258)
        top_k    : int  number of alternative predictions to return

        Returns
        -------
        (best_label, best_confidence, [(label, conf), ...] top-k list)
        """
        if not self._loaded or self.model is None:
            return ("Model not loaded", 0.0, [])

        tensor = (
            torch.tensor(sequence, dtype=torch.float32)
            .unsqueeze(0)               # add batch dim
            .to(self.device)
        )
        logits = self.model(tensor)                        # (1, num_classes)
        probs = torch.softmax(logits, dim=-1).squeeze(0)   # (num_classes,)

        k = min(top_k, len(self.labels))
        top_probs, top_idx = probs.topk(k)

        top_predictions = [
            (self.labels[i.item()], float(p.item()))
            for i, p in zip(top_idx, top_probs)
        ]
        best_label, best_conf = top_predictions[0]
        return (best_label, best_conf, top_predictions)

    # ── Properties ───────────────────────────────────────────────────────────
    @property
    def is_loaded(self) -> bool:
        return self._loaded
