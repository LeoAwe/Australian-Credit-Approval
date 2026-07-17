"""Shared utility functions for the Australian Credit Approval project."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[1]


def configure_logging(level: int = logging.INFO) -> None:
    """Configure standard project logging."""
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=level)


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV file with validation and logging."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    logging.info("Loading data from %s", path)
    return pd.read_csv(path)


def split_features_target(df: pd.DataFrame, target_col: str = "target") -> Tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into features and target."""
    if target_col not in df.columns:
        candidates = [c for c in df.columns if c.lower() in {"y", "class", "approved", "target"}]
        if candidates:
            target_col = candidates[-1]
        else:
            raise KeyError(f"Target column '{target_col}' not found.")
    return df.drop(columns=[target_col]), df[target_col]


def classification_metrics(y_true: Any, y_pred: Any, y_score: Any | None = None) -> Dict[str, Any]:
    """Return standard classification metrics."""
    output: Dict[str, Any] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_score is not None:
        output["roc_auc"] = roc_auc_score(y_true, y_score)
    return output
