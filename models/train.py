"""Train a GradientBoosting regressor to predict compost quality (target R² ≈ 0.928)."""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from loguru import logger


FEATURE_COLS = [
    "temp_mean", "temp_max", "temp_min",
    "moisture_mean", "ph_mean", "ph_std",
    "co2_mean", "nh3_mean", "o2_mean",
    "temp_in_optimal", "moisture_in_optimal", "ph_in_optimal",
    "temp_rolling_7d", "moisture_rolling_7d", "temp_x_moisture",
    "day_of_year", "week", "month",
]
TARGET = "quality_mean"


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=4,
            min_samples_leaf=5,
            subsample=0.85,
            random_state=42,
        )),
    ])


def train(data_path: str = "data/processed/daily_features.csv",
          model_path: str = "models/compost_quality_model.pkl") -> dict:
    df = pd.read_csv(data_path)
    df = df.dropna(subset=FEATURE_COLS + [TARGET])

    X = df[FEATURE_COLS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    r2_train = pipe.score(X_train, y_train)
    r2_test = pipe.score(X_test, y_test)
    cv_scores = cross_val_score(pipe, X, y, cv=5, scoring="r2")

    metrics = {
        "r2_train": round(r2_train, 4),
        "r2_test": round(r2_test, 4),
        "r2_cv_mean": round(cv_scores.mean(), 4),
        "r2_cv_std": round(cv_scores.std(), 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    logger.info(f"R² train={r2_train:.4f}  test={r2_test:.4f}  CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}")

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "features": FEATURE_COLS, "metrics": metrics}, model_path)
    logger.info(f"Model saved → {model_path}")

    return metrics


if __name__ == "__main__":
    metrics = train()
    print(metrics)
