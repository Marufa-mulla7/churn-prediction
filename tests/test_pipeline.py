"""
Basic sanity tests for the churn prediction pipeline.

Run:
    python -m pytest tests/
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_prep import clean, engineer_features, prepare  # noqa: E402

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "telco_churn_sample.csv"


def test_data_file_exists():
    assert DATA_PATH.exists(), "Run src/generate_sample_data.py first, or add the real dataset."


def test_clean_produces_no_nulls_in_target():
    df = pd.read_csv(DATA_PATH)
    cleaned = clean(df)
    assert cleaned["Churn"].isna().sum() == 0


def test_clean_converts_churn_to_binary():
    df = pd.read_csv(DATA_PATH)
    cleaned = clean(df)
    assert set(cleaned["Churn"].unique()) <= {0, 1}


def test_engineer_features_no_object_dtypes_left():
    df = pd.read_csv(DATA_PATH)
    cleaned = clean(df)
    engineered = engineer_features(cleaned)
    non_numeric = engineered.drop(columns=["customerID"], errors="ignore").select_dtypes(include="object")
    assert non_numeric.empty, f"Found un-encoded columns: {list(non_numeric.columns)}"


def test_prepare_returns_matching_lengths():
    X, y = prepare(str(DATA_PATH))
    assert len(X) == len(y)
    assert X.shape[0] > 0


def test_churn_rate_is_realistic():
    X, y = prepare(str(DATA_PATH))
    churn_rate = y.mean()
    assert 0.15 < churn_rate < 0.40, f"Churn rate {churn_rate:.1%} looks unrealistic"
