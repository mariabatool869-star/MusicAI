"""Train the LSTM music generation model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import MusicLSTM, create_network
from src.utils import load_config, resolve_path


class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        improved = False
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            improved = True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return improved


def _run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            targets = batch_y.argmax(dim=1).to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(batch_x)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * batch_x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += batch_x.size(0)

    return total_loss / total, correct / total


def run_training(config_path: Path | None = None) -> dict:
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    processed_dir = resolve_path(data_cfg["processed_dir"])
    x_path = processed_dir / "X.npy"
    y_path = processed_dir / "y.npy"
    vocab_path = processed_dir / "vocabulary.json"

    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError("Processed data not found. Run: python -m src.preprocess")

    x = np.load(x_path).astype(np.float32)
    y = np.load(y_path).astype(np.float32)

    with open(vocab_path, encoding="utf-8") as f:
        n_vocab = json.load(f)["n_vocab"]

    val_split = data_cfg["validation_split"]
    split_idx = int(len(x) * (1 - val_split))
    x_train, x_val = x[:split_idx], x[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=train_cfg["batch_size"],
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
        batch_size=train_cfg["batch_size"],
    )

    sequence_length = data_cfg["sequence_length"]
    model = create_network(
        input_shape=(sequence_length, 1),
        n_vocab=n_vocab,
        lstm_units=model_cfg["lstm_units"],
        dense_units=model_cfg["dense_units"],
        dropout=model_cfg["dropout"],
        bidirectional=model_cfg.get("bidirectional", False),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)

    checkpoint_dir = resolve_path(train_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = resolve_path(train_cfg["best_model_path"])
    best_model_path.parent.mkdir(parents=True, exist_ok=True)

    early_stop = EarlyStopping(patience=train_cfg["patience"])
    history: dict[str, list[float]] = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    best_val = float("inf")

    print(f"Training on {device} | {len(x_train)} train / {len(x_val)} val sequences")

    for epoch in range(1, train_cfg["epochs"] + 1):
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, device)

        scheduler.step(val_loss)
        history["loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)

        print(
            f"Epoch {epoch:03d} | loss {train_loss:.4f} acc {train_acc:.3f} "
            f"| val_loss {val_loss:.4f} val_acc {val_acc:.3f}"
        )

        torch.save(model.state_dict(), checkpoint_dir / f"epoch_{epoch:03d}.pt")

        if early_stop.step(val_loss):
            best_val = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "n_vocab": n_vocab,
                    "model_config": model_cfg,
                    "sequence_length": sequence_length,
                },
                best_model_path,
            )
            print(f"  -> Saved best model (val_loss={val_loss:.4f})")

        if early_stop.should_stop:
            print(f"Early stopping at epoch {epoch}")
            break

    with open(resolve_path("models/training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    summary = {
        "epochs_run": len(history["loss"]),
        "best_val_loss": best_val,
        "model_path": str(best_model_path),
    }
    print(f"Training complete. Best validation loss: {best_val:.4f}")
    print("Export for Streamlit upload: python scripts/export_bundle.py")
    return summary


def load_trained_model(model_path: Path | None = None) -> MusicLSTM:
    cfg = load_config()
    path = model_path or resolve_path(cfg["training"]["best_model_path"])
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run: python -m src.train")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model_cfg = checkpoint["model_config"]
    model = create_network(
        input_shape=(checkpoint["sequence_length"], 1),
        n_vocab=checkpoint["n_vocab"],
        lstm_units=model_cfg["lstm_units"],
        dense_units=model_cfg["dense_units"],
        dropout=model_cfg["dropout"],
        bidirectional=model_cfg.get("bidirectional", False),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


if __name__ == "__main__":
    run_training()
