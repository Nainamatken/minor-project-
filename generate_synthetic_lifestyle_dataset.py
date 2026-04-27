"""
Generate a training dataset that includes the new lifestyle parameters.

This script:
- Loads the existing `dataset/heart.csv` (real medical features + target)
- Adds the lifestyle columns:
  - smoking (0/1)
  - alcohol_intake (0/1)
  - physical_activity (0/1/2)
  - diet (0/1/2)
  - obesity (0/1)
- Writes `dataset/heart_lifestyle.csv`

Important:
- The lifestyle fields are *synthetic* (simulated) because the original dataset
  doesn't include them.
- We generate them with plausible distributions and mild correlation to risk
  (via age/chol/sex/target), so the model can train meaningfully with them.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd


INPUT_PATH = os.path.join("dataset", "heart.csv")
OUTPUT_PATH = os.path.join("dataset", "heart_lifestyle.csv")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def main() -> None:
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Missing input dataset: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    # Deterministic generation for reproducibility.
    rng = np.random.default_rng(42)

    # Pull some existing fields to condition lifestyle generation.
    age = pd.to_numeric(df.get("age"), errors="coerce").fillna(df["age"].median()).to_numpy()
    chol = pd.to_numeric(df.get("cholestoral"), errors="coerce").fillna(df["cholestoral"].median()).to_numpy()
    target = pd.to_numeric(df.get("target"), errors="coerce").fillna(0).to_numpy()

    sex_raw = df.get("sex", pd.Series(["Male"] * len(df)))
    sex_is_male = sex_raw.astype(str).str.strip().str.lower().eq("male").to_numpy().astype(float)

    # Normalize age/chol for smoother probability models.
    age_z = (age - np.mean(age)) / (np.std(age) + 1e-9)
    chol_z = (chol - np.mean(chol)) / (np.std(chol) + 1e-9)

    # ---- Synthetic lifestyle generation ----
    # Smoking probability: higher for male, slightly higher for higher age and higher risk.
    p_smoke = _sigmoid(-0.6 + 0.35 * sex_is_male + 0.15 * age_z + 0.35 * (target == 1))
    smoking = (rng.random(len(df)) < p_smoke).astype(int)

    # Alcohol probability: moderate baseline, higher for male and smokers.
    p_alcohol = _sigmoid(-0.4 + 0.25 * sex_is_male + 0.45 * smoking)
    alcohol_intake = (rng.random(len(df)) < p_alcohol).astype(int)

    # Physical activity: lower on average for higher age/chol and higher risk.
    # We compute probabilities for 0/1/2 by softmax-like construction.
    score_low = 0.6 + 0.25 * age_z + 0.25 * chol_z + 0.25 * (target == 1)
    score_mod = 0.2 - 0.05 * age_z - 0.05 * chol_z
    score_high = -0.4 - 0.20 * age_z - 0.20 * chol_z - 0.20 * (target == 1)
    scores = np.vstack([score_low, score_mod, score_high]).T
    scores = scores - scores.max(axis=1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / probs.sum(axis=1, keepdims=True)
    physical_activity = np.array([rng.choice([0, 1, 2], p=p) for p in probs], dtype=int)

    # Diet: unhealthy more likely with smoking/alcohol and higher chol.
    p_unhealthy = _sigmoid(-0.2 + 0.55 * smoking + 0.35 * alcohol_intake + 0.35 * chol_z)
    p_healthy = _sigmoid(-0.4 - 0.35 * smoking - 0.25 * alcohol_intake - 0.25 * chol_z)
    # Convert to 3-category distribution: [unhealthy, average, healthy]
    p_unhealthy = np.clip(p_unhealthy, 0.05, 0.85)
    p_healthy = np.clip(p_healthy, 0.05, 0.85)
    p_average = 1.0 - (0.5 * p_unhealthy + 0.5 * p_healthy)
    p_average = np.clip(p_average, 0.10, 0.80)
    total = p_unhealthy + p_average + p_healthy
    p_unhealthy, p_average, p_healthy = p_unhealthy / total, p_average / total, p_healthy / total
    diet = np.array(
        [rng.choice([0, 1, 2], p=[pu, pa, ph]) for pu, pa, ph in zip(p_unhealthy, p_average, p_healthy)],
        dtype=int,
    )

    # Obesity: more likely with unhealthy diet and low physical activity and higher chol.
    p_obesity = _sigmoid(-0.35 + 0.55 * (diet == 0) + 0.35 * (physical_activity == 0) + 0.25 * chol_z)
    obesity = (rng.random(len(df)) < p_obesity).astype(int)

    # Add columns (numeric as required).
    df["smoking"] = smoking
    df["alcohol_intake"] = alcohol_intake
    df["physical_activity"] = physical_activity
    df["diet"] = diet
    df["obesity"] = obesity

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote: {OUTPUT_PATH} (rows={len(df)}, cols={len(df.columns)})")


if __name__ == "__main__":
    main()

