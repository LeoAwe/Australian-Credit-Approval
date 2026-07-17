"""Prediction utilities for the Streamlit app."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np

from src.utils import get_project_root


def load_model(model_name: str = "xgboost"):
    """Load a saved model artifact."""
    model_path = get_project_root() / "models" / f"{model_name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run `python -m src.train_model` first.")
    return joblib.load(model_path)


def predict_approval(features: List[float], model_name: str = "xgboost") -> Dict[str, float | int | str]:
    """Predict approval for a single applicant feature vector."""
    model = load_model(model_name)
    X = np.array(features).reshape(1, -1)
    prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0, 1]) if hasattr(model, "predict_proba") else None
    return {
        "prediction": prediction,
        "label": "Approved" if prediction == 1 else "Rejected",
        "approval_probability": probability,
    }
