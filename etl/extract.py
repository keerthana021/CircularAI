"""Extracts raw sensor data from CSV files, databases, or simulated IoT streams."""

import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger


def generate_sensor_data(n_days: int = 365, output_path: str = "data/raw/sensor_data.csv") -> pd.DataFrame:
    """
    Simulate IoT sensor readings for a composting facility.
    Sensors: temperature (°C), moisture (%), pH, CO2 (ppm), NH3 (ppm), O2 (%).
    Target: compost_quality_index (0-100).
    """
    np.random.seed(42)
    n = n_days * 24  # hourly readings

    timestamps = pd.date_range("2023-01-01", periods=n, freq="h")
    day_of_year = np.arange(n) / 24

    # Seasonal temperature baseline + composting heat curve
    base_temp = 20 + 10 * np.sin(2 * np.pi * day_of_year / 365)
    composting_phase = np.clip(np.sin(np.pi * (day_of_year % 30) / 30), 0, 1)
    temperature = base_temp + 40 * composting_phase + np.random.normal(0, 2, n)

    moisture = 55 + 15 * np.sin(2 * np.pi * day_of_year / 30) + np.random.normal(0, 3, n)
    moisture = np.clip(moisture, 20, 85)

    ph = 7.0 + 1.5 * np.sin(2 * np.pi * day_of_year / 14) + np.random.normal(0, 0.3, n)
    ph = np.clip(ph, 4.5, 9.5)

    co2_ppm = 800 + 500 * composting_phase + np.random.normal(0, 50, n)
    nh3_ppm = 10 + 20 * composting_phase + np.random.normal(0, 2, n)
    o2_pct = 21 - 8 * composting_phase + np.random.normal(0, 1, n)

    # Compost quality: high quality = optimal temp (55-65°C), moisture (50-60%), pH (6.5-8)
    temp_score = np.exp(-((temperature - 60) ** 2) / (2 * 10**2)) * 100
    moisture_score = np.exp(-((moisture - 55) ** 2) / (2 * 8**2)) * 100
    ph_score = np.exp(-((ph - 7.2) ** 2) / (2 * 0.8**2)) * 100
    compost_quality = 0.4 * temp_score + 0.35 * moisture_score + 0.25 * ph_score
    compost_quality = np.clip(compost_quality + np.random.normal(0, 3, n), 0, 100)

    # Introduce ~2% missing values for realism
    mask = np.random.random(n) < 0.02
    temperature[mask] = np.nan

    df = pd.DataFrame({
        "timestamp": timestamps,
        "temperature_c": temperature.round(2),
        "moisture_pct": moisture.round(2),
        "ph": ph.round(3),
        "co2_ppm": co2_ppm.round(1),
        "nh3_ppm": nh3_ppm.round(2),
        "o2_pct": o2_pct.round(2),
        "compost_quality_index": compost_quality.round(2),
    })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Generated {len(df)} sensor records → {output_path}")
    return df


def load_raw_data(path: str = "data/raw/sensor_data.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    logger.info(f"Loaded {len(df)} raw records from {path}")
    return df
