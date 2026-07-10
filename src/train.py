"""
Trains and compares two models for churn prediction:
  1. Logistic Regression (baseline)
  2. XGBoost (final model)

Reports precision/recall/F1/ROC-AUC (not just accuracy, since churn is imbalanced).
Saves the final model + feature list to model/ for use by the Streamlit app.

Run:
    python src/train.py
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, roc_auc_score, precision_recall_fscore_support,
    confusion_matrix
)

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    # Fallback so the pipeline still runs in environments without XGBoost
    # installed (e.g. sandboxes without internet access). Install xgboost
    # via `pip install xgboost` to use the real final model.
    from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier
    HAS_XGBOOST = False

from data_prep import prepare

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_DIR.mkdir(exist_ok=True)


def evaluate(name, y_true, y_pred, y_proba):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary"
    )
    auc = roc_auc_score(y_true, y_proba)
    cm = confusion_matrix(y_true, y_pred).tolist()
    print(f"\n--- {name} ---")
    print(f"Precision: {precision:.3f}  Recall: {recall:.3f}  F1: {f1:.3f}  ROC-AUC: {auc:.3f}")
    print(classification_report(y_true, y_pred, target_names=["No Churn", "Churn"]))
    return {"precision": precision, "recall": recall, "f1": f1, "roc_auc": auc, "confusion_matrix": cm}


def main(data_path: str):
    X, y = prepare(data_path)
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # --- Baseline: Logistic Regression ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    log_reg = LogisticRegression(max_iter=1000, class_weight="balanced")
    log_reg.fit(X_train_scaled, y_train)
    lr_pred = log_reg.predict(X_test_scaled)
    lr_proba = log_reg.predict_proba(X_test_scaled)[:, 1]
    lr_metrics = evaluate("Logistic Regression (baseline)", y_test, lr_pred, lr_proba)

    # --- Final model: XGBoost ---
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    if HAS_XGBOOST:
        model = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            scale_pos_weight=scale_pos_weight, eval_metric="logloss",
            random_state=42,
        )
    else:
        model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)

    model.fit(X_train, y_train)
    xgb_pred = model.predict(X_test)
    xgb_proba = model.predict_proba(X_test)[:, 1]
    xgb_metrics = evaluate(
        f"{'XGBoost' if HAS_XGBOOST else 'GradientBoosting (xgboost not installed)'} (final model)",
        y_test, xgb_pred, xgb_proba,
    )

    # --- Save everything the app needs ---
    with open(MODEL_DIR / "model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open(MODEL_DIR / "feature_names.json", "w") as f:
        json.dump(feature_names, f)

    metrics = {"logistic_regression": lr_metrics, "xgboost": xgb_metrics}
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved model + metadata to {MODEL_DIR}/")
    return metrics


if __name__ == "__main__":
    main("data/telco_churn_real.csv")
