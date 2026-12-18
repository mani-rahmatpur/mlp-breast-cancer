"""
Training utilities for the MLP breast cancer classifier.

This module:
- Loads and preprocesses the dataset.
- Splits the training set further into train/validation subsets (stratified).
- Trains the MLP with BCEWithLogitsLoss + Adam + Early Stopping.
- Saves the best model checkpoint and the training history.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

from src.data import load_data, get_feature_target
from src.preprocess import preprocess_data
from src.model import build_model


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    input_dim: int,
    hidden_dims: tuple[int, ...] = (64, 32),
    dropout: float = 0.2,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    val_size: float = 0.15,
    patience: int = 15,
    seed: int = 42,
    checkpoint_path: str | Path = "checkpoints/best_mlp.pt",
    history_path: str | Path = "reports/training_history.json",
) -> tuple[nn.Module, dict]:
    """
    Train the MLP model with early stopping on an internal validation split.

    Args:
        X_train (np.ndarray): Scaled training features of shape (N, input_dim).
        y_train (np.ndarray): Training labels of shape (N,).
        input_dim (int): Number of input features.
        hidden_dims (tuple[int, ...]): Hidden layer sizes for the MLP.
        dropout (float): Dropout probability.
        epochs (int): Maximum number of training epochs.
        batch_size (int): Mini-batch size for DataLoader.
        lr (float): Learning rate for Adam optimizer.
        weight_decay (float): L2 regularization coefficient.
        val_size (float): Fraction of training data used for validation.
        patience (int): Early stopping patience (epochs without improvement).
        seed (int): Random seed for reproducibility.
        checkpoint_path (str | Path): Where to save the best model state dict.
        history_path (str | Path): Where to save the training history JSON.

    Returns:
        tuple[nn.Module, dict]: (best_trained_model, training_history)
    """
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Stratified split of training data into train/val so class balance is preserved
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=val_size,
        random_state=seed,
        stratify=y_train,
    )

    # Wrap data into TensorDatasets and DataLoaders
    train_dataset = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1),
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32).unsqueeze(1),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Build model, loss function, and optimizer
    model = build_model(
        input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    # Prepare checkpoint and history directories
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = Path(history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    history: dict = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "best_epoch": 0,
        "best_val_loss": float("inf"),
        "best_val_acc": 0.0,
    }

    best_val_loss = float("inf")
    best_val_acc = 0.0
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        # --- Training phase ---
        model.train()
        running_loss = 0.0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)

        train_loss = running_loss / len(train_dataset)

        # --- Validation phase ---
        model.eval()
        val_loss_sum = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss_sum += loss.item() * xb.size(0)

                # Convert logits to binary predictions using threshold 0.0 (sigmoid(x) > 0.5)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                correct += (preds == yb).sum().item()
                total += yb.size(0)

        val_loss = val_loss_sum / len(val_dataset)
        val_acc = correct / total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Save best model if validation loss improved
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            epochs_no_improve = 0

            torch.save(model.state_dict(), checkpoint_path)
            history["best_epoch"] = epoch
            history["best_val_loss"] = best_val_loss
            history["best_val_acc"] = best_val_acc
        else:
            epochs_no_improve += 1

        # Print progress every 5 epochs or at best updates
        if epoch == 1 or epoch % 5 == 0 or epochs_no_improve == 0:
            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

        # Early stopping check
        if epochs_no_improve >= patience:
            print(
                f"Early stopping triggered at epoch {epoch} "
                f"(no improvement for {patience} epochs)."
            )
            break

    # Save training history as JSON for reproducibility and reporting
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Load best weights back into the model before returning
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    print(
        f"\nTraining finished. Best epoch: {history['best_epoch']} | "
        f"Best Val Loss: {history['best_val_loss']:.4f} | "
        f"Best Val Acc: {history['best_val_acc']:.4f}"
    )
    print(f"Checkpoint saved to: {checkpoint_path}")
    print(f"History saved to:    {history_path}")

    return model, history


if __name__ == "__main__":
    """
    End-to-end training entry point:
    - Loads raw data
    - Preprocesses (scaled train/test split)
    - Trains MLP on the training subset (with internal validation)
    - Note: the test set is NOT used here; it is reserved for Step 6 evaluation.
    """
    data_path = Path("data/raw/data.csv")
    df = load_data(data_path)
    X, y = get_feature_target(df)

    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)

    train_model(
        X_train=X_train,
        y_train=y_train,
        input_dim=X_train.shape[1],
    )