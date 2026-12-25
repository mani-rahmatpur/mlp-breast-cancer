"""
End-to-end pipeline entry point for the MLP Breast Cancer project.

Usage:
    python main.py --config config.yaml
"""

import argparse
from pathlib import Path
import yaml

from src.data import load_data, get_feature_target
from src.preprocess import preprocess_data
from src.train import train_model
from src.evaluate import evaluate_model


def load_config(config_path: str | Path) -> dict:
    """Load YAML configuration file."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_pipeline(config: dict) -> None:
    """
    Execute the full ML pipeline:
    1. Load raw data
    2. Split features/target and preprocess (stratified split + scaling)
    3. Train MLP with early stopping (saving best checkpoint & history)
    4. Evaluate on untouched test set (metrics + plots)
    """
    # --- 1. Data loading ---
    df = load_data(config["data"]["raw_path"])
    X, y = get_feature_target(df)
    print(f"[1/4] Data loaded: {df.shape}")

    # --- 2. Preprocessing ---
    test_size = config["preprocess"]["test_size"]
    random_state = config["preprocess"]["random_state"]

    X_train, X_test, y_train, y_test, _ = preprocess_data(
        X, y, test_size=test_size, random_state=random_state
    )
    print(
        f"[2/4] Preprocessed -> "
        f"Train: {X_train.shape}, Test: {X_test.shape}"
    )

    # --- 3. Training ---
    model_cfg = config["model"]
    train_cfg = config["train"]
    out_cfg = config["outputs"]
    hidden_dims = tuple(model_cfg["hidden_dims"])

    model, history = train_model(
        X_train=X_train,
        y_train=y_train,
        input_dim=X_train.shape[1],
        hidden_dims=hidden_dims,
        dropout=model_cfg["dropout"],
        epochs=train_cfg["epochs"],
        batch_size=train_cfg["batch_size"],
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
        val_size=train_cfg["val_size"],
        patience=train_cfg["patience"],
        seed=train_cfg["seed"],
        checkpoint_path=out_cfg["checkpoint_path"],
        history_path=out_cfg["history_path"],
    )
    print("[3/4] Training completed.")

    # --- 4. Evaluation ---
    metrics = evaluate_model(
        checkpoint_path=out_cfg["checkpoint_path"],
        data_path=config["data"]["raw_path"],
        history_path=out_cfg["history_path"],
        metrics_path=out_cfg["metrics_path"],
        fig_dir=out_cfg["figures_dir"],
        hidden_dims=hidden_dims,
        dropout=model_cfg["dropout"],
        seed=random_state,
        test_size=test_size,
    )
    print("[4/4] Evaluation completed.")
    print(f"Pipeline finished successfully. Test Accuracy: {metrics['accuracy']:.4f}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the full MLP breast cancer classification pipeline."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to the YAML configuration file (default: config.yaml)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args.config)
    run_pipeline(cfg)