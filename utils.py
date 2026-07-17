"""Train baseline and advanced credit approval models."""

from __future__ import annotations

import json
import logging
from typing import Dict, Any

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None

from src.preprocess import preprocess
from src.utils import classification_metrics, configure_logging, get_project_root


def train_models() -> Dict[str, Any]:
    """Train models, evaluate them, and save artifacts."""
    X_train, X_test, y_train, y_test = preprocess()
    models: Dict[str, Any] = {
        "logistic_regression": LogisticRegression(max_iter=1000, solver="liblinear"),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
    }
    if XGBClassifier is not None:
        models["xgboost"] = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss")

    root = get_project_root()
    model_dir = root / "models"
    model_dir.mkdir(exist_ok=True)
    metrics = {}

    for name, model in models.items():
        logging.info("Training %s", name)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_score = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        metrics[name] = classification_metrics(y_test, y_pred, y_score)
        joblib.dump(model, model_dir / f"{name}.joblib")

    with open(model_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logging.info("Saved models and metrics to %s", model_dir)
    return metrics


def main() -> None:
    configure_logging()
    metrics = train_models()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
