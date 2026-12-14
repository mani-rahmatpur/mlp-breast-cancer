"""
Data loading and initial preprocessing utilities for the Breast Cancer Wisconsin dataset.

This module provides functions to load the raw CSV file, perform essential cleaning
(dropping irrelevant columns, mapping labels), and split the data into features (X)
and target (y).
"""

from pathlib import Path
import pandas as pd

# Columns in the Kaggle dataset that are not useful for model training:
# - "id": An arbitrary identifier.
# - "Unnamed: 32": An artifact column (often empty) present in the Kaggle CSV.
_DROP_COLUMNS = ["id", "Unnamed: 32"]

# The target column name in the dataset
_LABEL_COLUMN = "diagnosis"


def load_data(path: str | Path) -> pd.DataFrame:
    """
    Load the Breast Cancer Wisconsin dataset from a CSV file and perform initial cleaning.

    This function reads the raw CSV, drops unnecessary columns, and encodes the
    string labels ("M" for Malignant, "B" for Benign) into binary integers (1 and 0).

    Args:
        path (str | Path): The file path to the raw CSV dataset
                           (e.g., 'data/raw/data.csv').

    Returns:
        pd.DataFrame: A cleaned DataFrame with numeric features and a binary
                      target column ('diagnosis').

    Raises:
        FileNotFoundError: If the CSV file does not exist at the specified path.
        KeyError: If the target column ('diagnosis') is missing from the dataset.
        ValueError: If the target column contains unexpected values other than 'M' or 'B'.
    """
    path = Path(path)

    # Check if the file exists to provide a clear error message
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Please download it and place it under the data/raw/ directory."
        )

    # Load the dataset into a pandas DataFrame
    df = pd.read_csv(path)

    # Drop columns that are not features (like 'id' or empty 'Unnamed' columns)
    # We use a list comprehension to only drop columns that actually exist in the DataFrame
    df = df.drop(columns=[col for col in _DROP_COLUMNS if col in df.columns])

    # Ensure the target column exists before proceeding
    if _LABEL_COLUMN not in df.columns:
        raise KeyError(f"Expected target column '{_LABEL_COLUMN}' not found in the dataset.")

    # Encode the target labels:
    # 'M' (Malignant / malignant tumor) -> 1
    # 'B' (Benign / non-cancerous) -> 0
    df[_LABEL_COLUMN] = df[_LABEL_COLUMN].map({"M": 1, "B": 0})

    # Safety check: Ensure there are no NaN values in the target column after mapping
    if df[_LABEL_COLUMN].isna().any():
        raise ValueError("Unexpected values found in the 'diagnosis' column. Expected only 'M' or 'B'.")

    # Cast the target column to integer type
    df[_LABEL_COLUMN] = df[_LABEL_COLUMN].astype(int)

    return df


def get_feature_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Split a cleaned DataFrame into feature matrix (X) and target vector (y).

    Args:
        df (pd.DataFrame): The cleaned DataFrame returned by `load_data()`.

    Returns:
        tuple[pd.DataFrame, pd.Series]: A tuple containing:
            - X: DataFrame of all numerical features.
            - y: Series containing the binary target labels (0 or 1).
    """
    # Separate features (all columns except the target)
    X = df.drop(columns=[_LABEL_COLUMN])

    # Isolate the target column
    y = df[_LABEL_COLUMN]

    return X, y