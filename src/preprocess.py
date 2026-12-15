"""
Preprocessing utilities for the Breast Cancer Wisconsin dataset.

This module handles the train/test split and feature standardization.
It uses stratified sampling to preserve class balance and fits the scaler
strictly on the training set to prevent data leakage.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Split the dataset into stratified train/test sets and standardize features.

    The scaler is fitted ONLY on the training data and then applied to both
    train and test sets to avoid data leakage.

    Args:
        X (pd.DataFrame): Feature matrix (numerical columns only).
        y (pd.Series): Binary target vector (0 = Benign, 1 = Malignant).
        test_size (float, optional): Proportion of the dataset to use as test set.
            Defaults to 0.2 (20% test, 80% train).
        random_state (int, optional): Seed for reproducibility. Defaults to 42.

    Returns:
        tuple:
            - X_train_scaled (np.ndarray): Standardized training features.
            - X_test_scaled (np.ndarray): Standardized test features.
            - y_train (np.ndarray): Training labels.
            - y_test (np.ndarray): Test labels.
            - scaler (StandardScaler): Fitted scaler object (useful for inference).
    """
    # Ensure inputs are aligned and converted to NumPy arrays for scikit-learn/PyTorch
    X_array = X.to_numpy(dtype=np.float32)
    y_array = y.to_numpy(dtype=np.int64)

    # Perform a stratified split so that the class ratio is preserved in both sets.
    # Stratification is important here because the dataset has moderate class imbalance.
    X_train, X_test, y_train, y_test = train_test_split(
        X_array,
        y_array,
        test_size=test_size,
        random_state=random_state,
        stratify=y_array,
    )

    # Initialize a StandardScaler to transform each feature to mean=0, std=1.
    # This is critical for neural networks (MLPs) since they are sensitive to feature scale.
    scaler = StandardScaler()

    # Fit the scaler on the training data ONLY, then transform the training data.
    # Fitting on the entire dataset would cause data leakage.
    X_train_scaled = scaler.fit_transform(X_train)

    # Apply the already-fitted scaler to the test data (no new fitting here).
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


if __name__ == "__main__":
    """
    Quick sanity check: load the raw dataset, run preprocessing, and print
    shapes, class balances, and scaling statistics.
    """
    from src.data import load_data, get_feature_target

    data_path = Path("data/raw/data.csv")
    df = load_data(data_path)
    X, y = get_feature_target(df)

    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)

    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape:  {y_test.shape}")

    # Verify stratified split preserved class proportions
    print(f"Train malignant ratio: {y_train.mean():.4f}")
    print(f"Test  malignant ratio: {y_test.mean():.4f}")

    # Verify scaling: feature means should be ~0 and stds ~1 on the training set
    print(f"Train feature mean (should be ~0): {X_train.mean():.4f}")
    print(f"Train feature std  (should be ~1): {X_train.std():.4f}")