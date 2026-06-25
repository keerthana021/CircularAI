"""Load trained model and produce evaluation plots + prediction CSV."""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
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


def evaluate(data_path: str = "data/processed/daily_features.csv",
             model_path: str = "models/compost_quality_model.pkl",
             output_dir: str = "dashboard/evaluation"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    artifact = joblib.load(model_path)
    pipe = artifact["pipeline"]

    df = pd.read_csv(data_path, parse_dates=["date"])
    df = df.dropna(subset=FEATURE_COLS + [TARGET])
    X = df[FEATURE_COLS]
    y = df[TARGET]
    y_pred = pipe.predict(X)

    r2 = r2_score(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))

    logger.info(f"Eval → R²={r2:.4f}  MAE={mae:.3f}  RMSE={rmse:.3f}")

    # --- Figure 1: Actual vs Predicted ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"CircularAI Model Evaluation  (R² = {r2:.3f})", fontsize=14, fontweight="bold")

    axes[0].scatter(y, y_pred, alpha=0.5, s=20, color="#028090")
    lim = [min(y.min(), y_pred.min()) - 2, max(y.max(), y_pred.max()) + 2]
    axes[0].plot(lim, lim, "r--", lw=1.5)
    axes[0].set_xlabel("Actual Quality Index")
    axes[0].set_ylabel("Predicted Quality Index")
    axes[0].set_title("Actual vs Predicted")

    residuals = y - y_pred
    axes[1].hist(residuals, bins=30, color="#028090", edgecolor="white")
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set_xlabel("Residual")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/model_evaluation.png", dpi=150)
    plt.close()

    # --- Figure 2: Feature Importance ---
    gb_model = pipe.named_steps["model"]
    importances = pd.Series(gb_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    importances.plot(kind="barh", ax=ax, color="#028090")
    ax.set_title("Feature Importances – Gradient Boosting", fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/feature_importance.png", dpi=150)
    plt.close()

    # --- Save predictions CSV ---
    df["predicted_quality"] = y_pred
    df["residual"] = y - y_pred
    df[["date", TARGET, "predicted_quality", "residual"]].to_csv(
        f"{output_dir}/predictions.csv", index=False
    )

    logger.info(f"Evaluation outputs saved → {output_dir}/")
    return {"r2": r2, "mae": mae, "rmse": rmse}


if __name__ == "__main__":
    metrics = evaluate()
    print(metrics)
