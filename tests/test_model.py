import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import pytest

from etl.extract import generate_sensor_data
from etl.transform import run_transform
from models.train import train, FEATURE_COLS, TARGET


@pytest.fixture(scope="module")
def processed_df(tmp_path_factory):
    raw_path = str(tmp_path_factory.mktemp("raw") / "sensor_data.csv")
    proc_path = str(tmp_path_factory.mktemp("proc") / "daily_features.csv")
    raw = generate_sensor_data(n_days=365, output_path=raw_path)
    daily = run_transform(raw, output_path=proc_path)
    return proc_path


def test_model_achieves_target_r2(processed_df, tmp_path):
    model_path = str(tmp_path / "model.pkl")
    metrics = train(data_path=processed_df, model_path=model_path)
    assert metrics["r2_test"] >= 0.85, f"R² too low: {metrics['r2_test']}"


def test_model_metrics_present(processed_df, tmp_path):
    model_path = str(tmp_path / "model2.pkl")
    metrics = train(data_path=processed_df, model_path=model_path)
    for key in ["r2_train", "r2_test", "r2_cv_mean", "n_train", "n_test"]:
        assert key in metrics
