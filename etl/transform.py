"""Transform & quality-check raw sensor data, produce aggregated features."""

import pandas as pd
import numpy as np
from loguru import logger


SENSOR_COLS = ["temperature_c", "moisture_pct", "ph", "co2_ppm", "nh3_ppm", "o2_pct"]
OPTIMAL_RANGES = {
    "temperature_c": (45, 70),
    "moisture_pct": (45, 65),
    "ph": (6.0, 8.5),
    "co2_ppm": (400, 2000),
    "nh3_ppm": (0, 50),
    "o2_pct": (5, 21),
}


def quality_check(df: pd.DataFrame) -> pd.DataFrame:
    report = {}
    for col in SENSOR_COLS:
        missing = df[col].isna().sum()
        lo, hi = OPTIMAL_RANGES[col]
        out_of_range = ((df[col] < lo) | (df[col] > hi)).sum()
        report[col] = {"missing": int(missing), "out_of_range": int(out_of_range)}

    logger.info("Data quality report:")
    for col, stats in report.items():
        logger.info(f"  {col}: {stats['missing']} missing, {stats['out_of_range']} out-of-range")

    df["quality_flag"] = "OK"
    for col in SENSOR_COLS:
        lo, hi = OPTIMAL_RANGES[col]
        mask = (df[col] < lo) | (df[col] > hi)
        df.loc[mask, "quality_flag"] = "WARNING"

    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Forward-fill then interpolate missing sensor readings
    df[SENSOR_COLS] = df[SENSOR_COLS].ffill().interpolate(method="linear")
    # Remove duplicates
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    logger.info(f"Cleaned: {len(df)} records after dedup/interpolation")
    return df


def aggregate_hourly_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = df["timestamp"].dt.date

    agg = df.groupby("date").agg(
        temp_mean=("temperature_c", "mean"),
        temp_max=("temperature_c", "max"),
        temp_min=("temperature_c", "min"),
        moisture_mean=("moisture_pct", "mean"),
        ph_mean=("ph", "mean"),
        ph_std=("ph", "std"),
        co2_mean=("co2_ppm", "mean"),
        nh3_mean=("nh3_ppm", "mean"),
        o2_mean=("o2_pct", "mean"),
        quality_mean=("compost_quality_index", "mean"),
        quality_max=("compost_quality_index", "max"),
        warning_count=("quality_flag", lambda x: (x == "WARNING").sum()),
    ).reset_index()

    agg["date"] = pd.to_datetime(agg["date"])
    agg["day_of_year"] = agg["date"].dt.dayofyear
    agg["week"] = agg["date"].dt.isocalendar().week.astype(int)
    agg["month"] = agg["date"].dt.month

    logger.info(f"Aggregated to {len(agg)} daily records")
    return agg


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["temp_in_optimal"] = df["temp_mean"].between(55, 65).astype(int)
    df["moisture_in_optimal"] = df["moisture_mean"].between(50, 60).astype(int)
    df["ph_in_optimal"] = df["ph_mean"].between(6.5, 8.0).astype(int)
    df["temp_rolling_7d"] = df["temp_mean"].rolling(7, min_periods=1).mean()
    df["moisture_rolling_7d"] = df["moisture_mean"].rolling(7, min_periods=1).mean()
    df["temp_x_moisture"] = df["temp_mean"] * df["moisture_mean"]
    return df


def run_transform(raw_df: pd.DataFrame, output_path: str = "data/processed/daily_features.csv") -> pd.DataFrame:
    from pathlib import Path
    df = quality_check(raw_df)
    df = clean(df)
    daily = aggregate_hourly_to_daily(df)
    daily = add_features(daily)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output_path, index=False)
    logger.info(f"Saved processed data → {output_path}")
    return daily
