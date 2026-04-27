"""
Training script for Heart Attack Prediction.

Key changes vs the original version:
- Drops specialized medical parameters (`ca`, `thal`, `oldpeak`, `slope`, `restecg`,
  `thalach`, `exang`).
- Keeps only basic measurable parameters (`age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`).
- Adds lifestyle parameters (`smoking`, `alcohol_intake`, `physical_activity`, `diet`, `obesity`).
- Encodes categorical values into numeric form (with explicit mappings).
- Handles missing values / missing columns robustly.
- Trains a Logistic Regression model using `train_test_split`.
"""

from __future__ import annotations

import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATASET_PATH = os.path.join("dataset", "heart.csv")
DATASET_LIFESTYLE_PATH = os.path.join("dataset", "heart_lifestyle.csv")
MODEL_PATH = "model.pkl"

# Feature names expected by the UI and by `app.py`.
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

# Map our canonical feature names to the dataset column names.
# Note: the provided `heart.csv` uses different column names for some features.
DATASET_COLUMN_MAP = {
    "age": "age",
    "sex": "sex",
    "cp": "chest_pain_type",
    "trestbps": "resting_blood_pressure",
    "chol": "cholestoral",  # dataset spelling
    "fbs": "fasting_blood_sugar",
    # Lifestyle columns may or may not exist in the dataset; if missing, we fill with 0.
    "smoking": "smoking",
    "alcohol_intake": "alcohol_intake",
    "physical_activity": "physical_activity",
    "diet": "diet",
    "obesity": "obesity",
}


def _norm_str(x) -> str | None:
    if pd.isna(x):
        return None
    return str(x).strip().lower()


def encode_sex(value) -> float:
    """
    Encode `sex` into numeric values:
    - 1 = Male
    - 0 = Female
    """
    s = _norm_str(value)
    if s is None or s == "":
        return np.nan
    if s in {"male", "m"}:
        return 1.0
    if s in {"female", "f"}:
        return 0.0

    # Fall back: try parsing numeric strings (e.g., "0", "1")
    try:
        return float(s)
    except ValueError:
        return np.nan


def encode_cp(value) -> float:
    """
    Encode `cp` (chest pain type) into UCI-style numeric codes:
    - 0 = Asymptomatic
    - 1 = Typical angina
    - 2 = Atypical angina
    - 3 = Non-anginal pain
    """
    s = _norm_str(value)
    if s is None or s == "":
        return np.nan

    # Match by keyword to be robust to minor wording differences.
    if "asym" in s:
        return 0.0
    if "typical" in s:
        return 1.0
    if "atypical" in s:
        return 2.0
    if "non" in s and "anginal" in s:
        return 3.0
    if "non-anginal" in s:
        return 3.0

    # Fall back: try parsing numeric strings (e.g., "0", "1", "2", "3")
    try:
        return float(s)
    except ValueError:
        return np.nan


def encode_fbs(value) -> float:
    """
    Encode `fbs` (fasting blood sugar) into numeric values:
    - 1 = Greater than 120
    - 0 = Lower than (or equal to) 120
    """
    s = _norm_str(value)
    if s is None or s == "":
        return np.nan

    if "greater" in s and "120" in s:
        return 1.0
    if "lower" in s and "120" in s:
        return 0.0

    # Some variants might omit units; try generic numeric parsing.
    try:
        return float(s)
    except ValueError:
        return np.nan


def encode_binary_code(value) -> float:
    """
    Encode binary lifestyle fields where:
    - 1 = Yes
    - 0 = No
    Accepts numeric strings/values as well.
    """
    s = _norm_str(value)
    if s is None or s == "":
        return np.nan

    if s in {"1", "yes", "y", "true", "t"}:
        return 1.0
    if s in {"0", "no", "n", "false", "f"}:
        return 0.0

    try:
        return float(s)
    except ValueError:
        return np.nan


def encode_physical_activity(value) -> float:
    """
    Encode `physical_activity` into:
    - 0 = Low
    - 1 = Moderate
    - 2 = High
    """
    s = _norm_str(value)
    if s is None or s == "":
        return np.nan

    if s in {"low", "l"}:
        return 0.0
    if s in {"moderate", "med", "mid"}:
        return 1.0
    if s in {"high", "h"}:
        return 2.0

    try:
        return float(s)
    except ValueError:
        return np.nan


def encode_diet(value) -> float:
    """
    Encode `diet` into:
    - 0 = Unhealthy
    - 1 = Average
    - 2 = Healthy
    """
    s = _norm_str(value)
    if s is None or s == "":
        return np.nan

    if s in {"unhealthy", "poor", "bad"}:
        return 0.0
    if s in {"average", "avg", "fair", "medium", "med"}:
        return 1.0
    if s in {"healthy", "good", "great"}:
        return 2.0

    try:
        return float(s)
    except ValueError:
        return np.nan


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    # Target
    if "target" in df.columns:
        target_col = "target"
    else:
        target_col = df.columns[-1]

    y = pd.to_numeric(df[target_col], errors="coerce")

    # Build X with exactly the desired feature columns.
    X = pd.DataFrame(index=df.index)
    for feat in FEATURE_COLUMNS:
        src_col = DATASET_COLUMN_MAP.get(feat)
        if src_col in df.columns:
            X[feat] = df[src_col]
        else:
            warnings.warn(
                f"Dataset is missing column '{src_col}'. Filling feature '{feat}' with 0.",
                RuntimeWarning,
            )
            X[feat] = 0

    # Encode categoricals to numeric codes.
    X["sex"] = X["sex"].apply(encode_sex)
    X["cp"] = X["cp"].apply(encode_cp)
    X["fbs"] = X["fbs"].apply(encode_fbs)
    X["smoking"] = X["smoking"].apply(encode_binary_code)
    X["alcohol_intake"] = X["alcohol_intake"].apply(encode_binary_code)
    X["obesity"] = X["obesity"].apply(encode_binary_code)
    X["physical_activity"] = X["physical_activity"].apply(encode_physical_activity)
    X["diet"] = X["diet"].apply(encode_diet)

    # Ensure remaining features are numeric.
    numeric_cols = [c for c in FEATURE_COLUMNS if c not in {"sex", "cp", "fbs"}]
    for col in numeric_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # Handle missing values.
    # For numeric columns, use median (fallback to 0 if column is all-NaN).
    for col in FEATURE_COLUMNS:
        if X[col].isna().any():
            if col in {"sex", "cp", "fbs"}:
                # For these discrete codes, use mode where possible.
                mode = X[col].mode(dropna=True)
                fill_value = float(mode.iloc[0]) if not mode.empty else 0.0
            else:
                median = X[col].median()
                fill_value = float(median) if not np.isnan(median) else 0.0
            X[col] = X[col].fillna(fill_value)

    # Ensure no NaNs remain.
    X = X.fillna(0.0)

    # Final safety: everything should be numeric.
    if not all(pd.api.types.is_numeric_dtype(X[c]) for c in FEATURE_COLUMNS):
        raise ValueError("Not all features are numeric after preprocessing.")

    # Logistic regression expects numeric arrays.
    X = X.astype(float)
    y = y.astype(int)

    return X, y


def main() -> None:
    dataset_to_use = DATASET_LIFESTYLE_PATH if os.path.exists(DATASET_LIFESTYLE_PATH) else DATASET_PATH
    if not os.path.exists(dataset_to_use):
        raise FileNotFoundError(f"Dataset not found at: {dataset_to_use}")

    df = pd.read_csv(dataset_to_use)
    X, y = build_feature_matrix(df)

    # Split dataset (stratify if possible for balanced evaluation).
    stratify = y if len(pd.unique(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    # Train model (StandardScaler + tuned Logistic Regression) with cross-validation.
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, solver="liblinear")),
        ]
    )

    param_grid = {
        "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "clf__penalty": ["l1", "l2"],
        "clf__class_weight": [None, "balanced"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_

    # Accuracy
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Best CV Params: {search.best_params_}")
    print(f"CV Best Accuracy: {search.best_score_:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("Classification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    # Save trained model + feature order so prediction code matches exactly.
    artifacts = {"model": model, "feature_columns": FEATURE_COLUMNS}
    joblib.dump(artifacts, MODEL_PATH)
    print("Model trained and saved successfully!")


if __name__ == "__main__":
    main()