"""Load processed data to SQLite (local) or export for Power BI."""

import pandas as pd
from pathlib import Path
from sqlalchemy import create_engine
from loguru import logger


def load_to_sqlite(df: pd.DataFrame, db_path: str = "data/circular_ai.db", table: str = "daily_sensor_features"):
    engine = create_engine(f"sqlite:///{db_path}")
    df.to_sql(table, engine, if_exists="replace", index=False)
    logger.info(f"Loaded {len(df)} rows → sqlite://{db_path}::{table}")


def export_for_powerbi(df: pd.DataFrame, output_dir: str = "dashboard/powerbi_exports"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Main feature table
    df.to_excel(f"{output_dir}/sensor_features.xlsx", index=False, sheet_name="DailyFeatures")

    # Monthly summary for KPI cards
    monthly = df.groupby("month").agg(
        avg_quality=("quality_mean", "mean"),
        avg_temp=("temp_mean", "mean"),
        avg_moisture=("moisture_mean", "mean"),
        total_warnings=("warning_count", "sum"),
    ).reset_index()
    monthly.to_excel(f"{output_dir}/monthly_summary.xlsx", index=False, sheet_name="MonthlySummary")

    logger.info(f"Power BI exports saved → {output_dir}/")


def run_load(df: pd.DataFrame):
    load_to_sqlite(df)
    export_for_powerbi(df)
