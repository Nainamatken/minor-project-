"""
Model utilities for Heart Attack Prediction.

The training script saves `model.pkl` as a joblib artifact:
  {"model": <sklearn estimator>, "feature_columns": [ ... feature order ... ]}

This module centralizes:
- Loading the artifact
- Building the numeric input vector in the exact same feature order
  used during training
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd


MODEL_PATH = "model.pkl"

# Must match `train_model.py`.
FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "smoking",
    "alcohol_intake",
    "physical_activity",
    "diet",
    "obesity",
]


def load_artifacts(model_path: str = MODEL_PATH) -> tuple[Any, list[str]]:
    artifacts = joblib.load(model_path)
    if isinstance(artifacts, dict) and "model" in artifacts:
        model = artifacts["model"]
        feature_columns = artifacts.get("feature_columns", FEATURE_COLUMNS)
        return model, list(feature_columns)

    # Backward-compatible fallback: old code may have saved only the estimator.
    return artifacts, FEATURE_COLUMNS


def build_feature_vector(input_values: dict[str, Any], feature_columns: list[str]) -> pd.DataFrame:
    """
    Build a single-row numeric feature vector in the expected column order.

    Returning a DataFrame (with column names) ensures the trained pipeline
    (scaler + classifier) receives features in the exact same order as training.
    """
    missing = [c for c in feature_columns if c not in input_values]
    if missing:
        raise ValueError(f"Missing required input feature(s): {missing}")

    vec = [float(input_values[c]) for c in feature_columns]
    return pd.DataFrame([vec], columns=feature_columns, dtype=float)
