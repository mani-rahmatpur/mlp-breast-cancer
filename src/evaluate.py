"""
Evaluation utilities for the trained MLP breast cancer classifier.

This module:
- Loads the raw dataset and reproduces the exact same train/test split as training.
- Loads the best saved checkpoint (checkpoints/best_mlp.pt).
- Computes test-set metrics: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix.
- Saves metrics to reports/test_metrics.json.
- Generates plots: training curves, confusion matrix, and ROC curve.
"""

import json
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

from src.data import load_data, get_feature_target
from src.preprocess import preprocess_data
from src.model import build_model


def plot_training_curves(history_path: str | Path, fig_dir: str | Path) -> None:
    """Plot training/validation loss and validation accuracy from history JSON."""
    history_path = Path(history_path)
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(history_path, "r", encoding="utf-8") as f:
        history = json.load(f)

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Loss curve
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#3B7EA1")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="#C44A4A")
    axes[0].axvline(
        history["best_epoch"], color="green", linestyle="--",
        label=f"Best Epoch ({history['best_epoch']})"
    )
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy curve
    axes[1].plot(epochs, history["val_acc"], label="Val Accuracy", color="#4C9F70")
    axes[1].axvline(
        history["best_epoch"], color="green", linestyle="--",
        label=f"Best Epoch ({history['best_epoch']})"
    )
    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "training_curves.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def evaluate_model(
    checkpoint_path: str | Path = "checkpoints/best_mlp.pt",
    data_path: str | Path = "data/raw/data.csv",
    history_path: str | Path = "reports/training_history.json",
    metrics_path: str | Path = "reports/test_metrics.json",
    fig_dir: str | Path = "reports/figures",
    hidden_dims: tuple[int, ...] = (64, 32),
    dropout: float = 0.2,
    seed: int = 42,
    test_size: float = 0.2,
) -> dict:
    """
    Load the best checkpoint, evaluate on the untouched test set,
    and save metrics + plots.

    Returns:
        dict: Dictionary of computed test metrics.
    """
    checkpoint_path = Path(checkpoint_path)
    metrics_path = Path(metrics_path)
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    # Reproduce exact same preprocessing/split as training (deterministic via seed=42)
    df = load_data(data_path)
    X, y = get_feature_target(df)
    _, X_test, _, y_test, _ = preprocess_data(
        X, y, test_size=test_size, random_state=seed
    )

    input_dim = X_test.shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build model and load best weights
    model = build_model(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    # Forward pass on test set
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = model(X_test_tensor).squeeze(1)
        probs = torch.sigmoid(logits).cpu().numpy()

    preds = (probs >= 0.5).astype(int)

    # Compute metrics
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    roc_auc = roc_auc_score(y_test, probs)
    cm = confusion_matrix(y_test, preds)

    metrics = {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test, preds, target_names=["Benign (0)", "Malignant (1)"], output_dict=True
        ),
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=== Test Set Evaluation ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print("\nConfusion Matrix (TN, FP, FN, TP):")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=["Benign (0)", "Malignant (1)"]))

    # --- Plot 1: Confusion Matrix ---
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Benign (0)", "Malignant (1)"],
        yticklabels=["Benign (0)", "Malignant (1)"],
        ax=ax
    )
    ax.set_title("Confusion Matrix (Test Set)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_matrix.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    # --- Plot 2: ROC Curve ---
    fpr, tpr, _ = roc_curve(y_test, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#3B7EA1", lw=2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Baseline")
    ax.set_title("ROC Curve (Test Set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "roc_curve.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    # --- Plot 3: Training Curves ---
    if Path(history_path).exists():
        plot_training_curves(history_path, fig_dir)

    print(f"\nMetrics saved to: {metrics_path}")
    print(f"Plots saved to:   {fig_dir}")

    return metrics


if __name__ == "__main__":
    evaluate_model()