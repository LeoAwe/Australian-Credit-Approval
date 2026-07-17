"""Preprocessing pipeline for Australian Credit Approval."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils import configure_logging, get_project_root, load_csv, split_features_target


def find_dataset() -> Path:
    """Find a usable dataset file in data/raw or fallback to sample_data."""
    root = get_project_root()
    candidates = list((root / "data" / "raw").glob("*.csv"))
    if not candidates:
        candidates = list((root / "data" / "sample_data").glob("*.csv"))
    if not candidates:
        raise FileNotFoundError("No CSV dataset found in data/raw or data/sample_data.")
    return candidates[0]


def preprocess(test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load data, split features/target, scale numeric features, and save outputs."""
    dataset_path = find_dataset()
    df = load_csv(dataset_path)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

    root = get_project_root()
    processed_dir = root / "data" / "processed"
    model_dir = root / "models"
    processed_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    pd.concat([X_train_scaled, y_train.rename("target")], axis=1).to_csv(processed_dir / "train.csv", index=False)
    pd.concat([X_test_scaled, y_test.rename("target")], axis=1).to_csv(processed_dir / "test.csv", index=False)
    joblib.dump(scaler, model_dir / "scaler.joblib")

    logging.info("Saved processed train/test files and scaler.")
    return X_train_scaled, X_test_scaled, y_train, y_test


def main() -> None:
    configure_logging()
    preprocess()


if __name__ == "__main__":
    main()
