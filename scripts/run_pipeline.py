"""End-to-end pipeline: generate → ETL → train → evaluate."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from etl.extract import generate_sensor_data, load_raw_data
from etl.transform import run_transform
from etl.load import run_load
from models.train import train
from models.evaluate import evaluate


def main():
    logger.info("=== CircularAI ETL Pipeline START ===")

    logger.info("Step 1/5: Generating sensor data...")
    generate_sensor_data(n_days=365, output_path="data/raw/sensor_data.csv")

    logger.info("Step 2/5: Loading raw data...")
    raw_df = load_raw_data("data/raw/sensor_data.csv")

    logger.info("Step 3/5: Transform & aggregate...")
    daily_df = run_transform(raw_df, output_path="data/processed/daily_features.csv")

    logger.info("Step 4/5: Loading to DB & Power BI exports...")
    run_load(daily_df)

    logger.info("Step 5/5: Training model...")
    train_metrics = train(
        data_path="data/processed/daily_features.csv",
        model_path="models/compost_quality_model.pkl",
    )
    logger.info(f"Train metrics: {train_metrics}")

    logger.info("Step 6/5: Evaluating model...")
    eval_metrics = evaluate(
        data_path="data/processed/daily_features.csv",
        model_path="models/compost_quality_model.pkl",
        output_dir="dashboard/evaluation",
    )
    logger.info(f"Eval metrics: {eval_metrics}")

    logger.info("=== Pipeline COMPLETE ===")
    logger.info(f"Final R² = {eval_metrics['r2']:.4f}  MAE = {eval_metrics['mae']:.3f}  RMSE = {eval_metrics['rmse']:.3f}")


if __name__ == "__main__":
    main()
