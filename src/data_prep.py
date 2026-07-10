"""
Data cleaning and feature engineering for the churn prediction pipeline.

Run directly to see a quick summary of the cleaned data:
    python src/data_prep.py
"""
import pandas as pd
import numpy as np

BINARY_YES_NO_COLS = [
    "Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"
]

CATEGORICAL_COLS = [
    "gender", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaymentMethod"
]

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # TotalCharges is sometimes a blank string in the real dataset for new
    # customers (tenure=0). Coerce to numeric and fill sensibly.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Drop rows with an unusable target
    df = df.dropna(subset=["Churn"])

    # Standardize Yes/No columns to 1/0
    for col in BINARY_YES_NO_COLS:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0}).astype(int)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Tenure buckets — churn behavior differs a lot by how new a customer is
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 200],
        labels=["0-6mo", "7-12mo", "13-24mo", "25-48mo", "49mo+"],
    )

    # Count of add-on services a customer has (proxy for engagement/stickiness)
    addon_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    df["num_addons"] = df[addon_cols].apply(
        lambda col: (col == "Yes").astype(int)
    ).sum(axis=1)

    # Average monthly spend so far (guards divide-by-zero for tenure=0)
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

    # One-hot encode remaining categoricals
    cat_cols_present = [c for c in CATEGORICAL_COLS if c in df.columns]
    df = pd.get_dummies(df, columns=cat_cols_present, drop_first=True)
    df = pd.get_dummies(df, columns=["tenure_bucket"], drop_first=True)

    return df


def prepare(path: str):
    """Full pipeline: load -> clean -> feature engineer -> split X/y."""
    df = load_raw(path)
    df = clean(df)
    df = engineer_features(df)

    drop_cols = [c for c in ["customerID"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    y = df["Churn"]
    X = df.drop(columns=["Churn"])
    return X, y


if __name__ == "__main__":
    X, y = prepare("data/telco_churn_sample.csv")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Churn rate: {y.mean():.1%}")
    print(f"Columns: {list(X.columns)[:10]}... ({len(X.columns)} total)")
