"""
Training script for the ISL Sign Language CNN + LSTM model.

Usage:
    python training/train.py
    python training/train.py --epochs 50 --batch-size 32 --lr 0.001 --patience 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.sign_model import ISLDataset, SignLanguageCNNLSTM

ROOT     = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"


# ── Data loading ──────────────────────────────────────────────────────────────
def load_data():
    """Load and concatenate all processed .npy files."""
    lm_dir = PROC_DIR / "landmarks"
    lb_dir = PROC_DIR / "labels"

    X_parts, y_parts = [], []
    for x_file in sorted(lm_dir.glob("*_X.npy")):
        name   = x_file.stem.replace("_X", "")
        y_file = lb_dir / f"{name}_y.npy"
        if not y_file.exists():
            logger.warning(f"Missing label file for {name} — skipping")
            continue
        X = np.load(str(x_file))
        y = np.load(str(y_file), allow_pickle=True)
        X_parts.append(X)
        y_parts.append(y)
        logger.info(f"  Loaded {name}: X={X.shape}  y={y.shape}")

    if not X_parts:
        logger.error(
            "No processed data found!\n"
            "Run:  python preprocessing/prepare_data.py"
        )
        sys.exit(1)

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    logger.info(f"Total: X={X.shape}  y={y.shape}  classes={len(set(y))}")
    return X, y


# ── Evaluation helper ─────────────────────────────────────────────────────────
def evaluate(model, loader, criterion, device, label_names):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            preds  = logits.argmax(1)

            total_loss += loss.item() * X_batch.size(0)
            correct    += (preds == y_batch).sum().item()
            total      += X_batch.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy, all_preds, all_targets


# ── Training loop ─────────────────────────────────────────────────────────────
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────
    X, y = load_data()
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_ds = ISLDataset(X_train, y_train)
    val_ds   = ISLDataset(X_val,   y_val,   label_map=train_ds.label_map)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=0,
    )

    logger.info(
        f"Train={len(train_ds)}  Val={len(val_ds)}  "
        f"Classes={train_ds.num_classes}"
    )

    # ── Model ─────────────────────────────────────────────────────────────
    model = SignLanguageCNNLSTM(
        input_dim=int(X.shape[2]),
        cnn_channels=128,
        hidden_dim=128,
        num_layers=2,
        num_classes=train_ds.num_classes,
        dropout=0.3,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # ── Training ──────────────────────────────────────────────────────────
    best_val_acc   = 0.0
    epochs_no_improve = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for X_batch, y_batch in tqdm(
            train_loader,
            desc=f"Epoch {epoch:03d}/{args.epochs}",
            leave=False,
        ):
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * X_batch.size(0)
            correct    += (logits.argmax(1) == y_batch).sum().item()
            total      += X_batch.size(0)

        train_loss = total_loss / total
        train_acc  = correct / total

        val_loss, val_acc, _, _ = evaluate(
            model, val_loader, criterion, device,
            list(train_ds.label_map.keys()),
        )
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        logger.info(
            f"Epoch {epoch:03d}  "
            f"Train Loss={train_loss:.4f} Acc={train_acc:.4f}  |  "
            f"Val Loss={val_loss:.4f} Acc={val_acc:.4f}  "
            f"LR={scheduler.get_last_lr()[0]:.6f}"
        )

        # ── Save best ────────────────────────────────────────────────────
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), str(MODEL_DIR / "sign_model.pth"))
            np.save(
                str(MODEL_DIR / "label_map.npy"),
                np.array(list(train_ds.label_map.keys())),
            )
            logger.info(f"  ↳ ✓ New best  val_acc={val_acc:.4f}  (saved)")
        else:
            epochs_no_improve += 1

        # ── Early stopping ───────────────────────────────────────────────
        if epochs_no_improve >= args.patience:
            logger.info(
                f"Early stopping after {epoch} epochs "
                f"(no improvement for {args.patience} epochs)"
            )
            break

    logger.info(f"Training complete — best val_acc={best_val_acc:.4f}")

    # ── Save training history ─────────────────────────────────────────────
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(str(MODEL_DIR / "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    logger.info("Training history saved to models/training_history.json")

    # ── Final evaluation + classification report ──────────────────────────
    best_state = torch.load(
        str(MODEL_DIR / "sign_model.pth"),
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(best_state)
    label_names = list(train_ds.label_map.keys())
    _, final_acc, preds, targets = evaluate(
        model, val_loader, criterion, device, label_names
    )
    logger.info(f"Final val accuracy (best model): {final_acc:.4f}")

    report = classification_report(
        targets, preds,
        target_names=label_names,
        zero_division=0,
    )
    logger.info(f"\nClassification Report:\n{report}")

    # Save confusion matrix as JSON
    cm = confusion_matrix(targets, preds).tolist()
    with open(str(MODEL_DIR / "confusion_matrix.json"), "w") as f:
        json.dump({"labels": label_names, "matrix": cm}, f, indent=2)
    logger.info("Confusion matrix saved to models/confusion_matrix.json")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train ISL CNN+LSTM model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs",     type=int,   default=50,    help="Max training epochs")
    parser.add_argument("--batch-size", type=int,   default=32,    help="Batch size")
    parser.add_argument("--lr",         type=float, default=0.001, help="Initial learning rate")
    parser.add_argument("--patience",   type=int,   default=10,    help="Early-stopping patience")
    args = parser.parse_args()

    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
    )

    train(args)
    train(args)
