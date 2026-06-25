import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import pytest

from etl.extract import generate_sensor_data
from etl.transform import quality_check, clean, aggregate_hourly_to_daily, add_features, run_transform


@pytest.fixture(scope="module")
def raw_df(tmp_path_factory):
    p = tmp_path_factory.mktemp("data") / "sensor_data.csv"
    df = generate_sensor_data(n_days=30, output_path=str(p))
    return df


def test_generate_sensor_data_shape(raw_df):
    assert len(raw_df) == 30 * 24
    assert "temperature_c" in raw_df.columns
    assert "compost_quality_index" in raw_df.columns


def test_generate_missing_values(raw_df):
    # ~2% missing temperature expected
    missing_pct = raw_df["temperature_c"].isna().mean()
    assert 0 < missing_pct < 0.1


def test_quality_check_adds_flag(raw_df):
    df = quality_check(raw_df.copy())
    assert "quality_flag" in df.columns
    assert set(df["quality_flag"].unique()).issubset({"OK", "WARNING"})


def test_clean_removes_nulls(raw_df):
    df = quality_check(raw_df.copy())
    df = clean(df)
    assert df["temperature_c"].isna().sum() == 0


def test_aggregate_daily_shape(raw_df):
    df = quality_check(raw_df.copy())
    df = clean(df)
    daily = aggregate_hourly_to_daily(df)
    assert len(daily) == 30
    assert "temp_mean" in daily.columns


def test_add_features(raw_df):
    df = quality_check(raw_df.copy())
    df = clean(df)
    daily = aggregate_hourly_to_daily(df)
    daily = add_features(daily)
    assert "temp_in_optimal" in daily.columns
    assert daily["temp_in_optimal"].isin([0, 1]).all()


def test_quality_index_range(raw_df):
    assert (raw_df["compost_quality_index"].dropna() >= 0).all()
    assert (raw_df["compost_quality_index"].dropna() <= 100).all()
