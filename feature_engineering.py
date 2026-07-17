"""Evaluate saved models on the processed test dataset."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.utils import classification_metrics, configure_logging, get_project_root, split_features_target


def evaluate_saved_models() -> dict:
    """Load saved models and evaluate them on data/processed/test.csv."""
    root = get_project_root()
    test_path = root / "data" / "processed" / "test.csv"
    model_dir = root / "models"
    if not test_path.exists():
        raise FileNotFoundError("Processed test data not found. Run `python -m src.preprocess` first.")
    df = pd.read_csv(test_path)
    X_test, y_test = split_features_target(df)
    results = {}
    for model_path in model_dir.glob("*.joblib"):
        if model_path.name == "scaler.joblib":
            continue
        model = joblib.load(model_path)
        y_pred = model.predict(X_test)
        y_score = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        results[model_path.stem] = classification_metrics(y_test, y_pred, y_score)
    return results


def main() -> None:
    configure_logging()
    print(json.dumps(evaluate_saved_models(), indent=2))


if __name__ == "__main__":
    main()
