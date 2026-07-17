"""Feature engineering utilities."""

from __future__ import annotations

import pandas as pd


def add_basic_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Create simple interaction features for numeric variables.

    Because the dataset is anonymized, this function avoids domain-specific
    assumptions and creates conservative numeric interactions only when columns
    exist.
    """
    engineered = df.copy()
    numeric_cols = engineered.select_dtypes(include="number").columns.tolist()
    if len(numeric_cols) >= 2:
        engineered[f"{numeric_cols[0]}_x_{numeric_cols[1]}"] = engineered[numeric_cols[0]] * engineered[numeric_cols[1]]
    if len(numeric_cols) >= 3:
        denominator = engineered[numeric_cols[2]].replace(0, 1)
        engineered[f"{numeric_cols[0]}_to_{numeric_cols[2]}_ratio"] = engineered[numeric_cols[0]] / denominator
    return engineered
