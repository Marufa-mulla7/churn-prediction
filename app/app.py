"""
Streamlit dashboard: predict churn risk for a customer and show why.

Run:
    streamlit run app/app.py
"""
import json
import pickle
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data_prep import clean, engineer_features  # noqa: E402
from explain import ChurnExplainer, format_reason  # noqa: E402

st.set_page_config(page_title="Churn Risk Predictor", page_icon="📉", layout="centered")

MODEL_DIR = ROOT / "model"


@st.cache_resource
def load_model():
    with open(MODEL_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(MODEL_DIR / "feature_names.json") as f:
        feature_names = json.load(f)
    return model, feature_names


st.title("📉 Customer Churn Risk Predictor")
st.caption(
    "Estimates the probability that a customer will churn and explains "
    "the top factors driving that prediction — built for retention teams "
    "to prioritize outreach."
)

model, feature_names = load_model()
explainer = ChurnExplainer(model, feature_names)


@st.cache_data
def load_metrics():
    with open(MODEL_DIR / "metrics.json") as f:
        return json.load(f)


with st.expander("📊 Model performance details"):
    metrics = load_metrics()
    lr = metrics["logistic_regression"]
    xgb = metrics["xgboost"]

    st.subheader("Baseline vs. final model")
    metric_names = ["Precision", "Recall", "F1", "ROC-AUC"]
    lr_values = [lr["precision"], lr["recall"], lr["f1"], lr["roc_auc"]]
    xgb_values = [xgb["precision"], xgb["recall"], xgb["f1"], xgb["roc_auc"]]

    fig = go.Figure(data=[
        go.Bar(name="Logistic Regression (baseline)", x=metric_names, y=lr_values),
        go.Bar(name="XGBoost (final)", x=metric_names, y=xgb_values),
    ])
    fig.update_layout(barmode="group", yaxis_range=[0, 1], height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("XGBoost confusion matrix (test set)")
    cm = xgb["confusion_matrix"]
    cm_fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=["Predicted: No Churn", "Predicted: Churn"],
        y=["Actual: No Churn", "Actual: Churn"],
        colorscale="Reds",
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 20},
    ))
    cm_fig.update_layout(height=350)
    st.plotly_chart(cm_fig, use_container_width=True)
    st.caption(
        "Bottom-right = correctly caught churners. Bottom-left = churners the "
        "model missed. Top-right = false alarms — customers flagged who wouldn't "
        "have churned."
    )
with st.form("customer_form"):
    st.subheader("Customer details")
    col1, col2 = st.columns(2)

    with col1:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.number_input("Monthly charges ($)", 18.0, 120.0, 65.0)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        payment_method = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        senior_citizen = st.checkbox("Senior citizen")

    with col2:
        partner = st.checkbox("Has partner")
        dependents = st.checkbox("Has dependents")
        tech_support = st.selectbox("Tech support", ["Yes", "No"])
        online_security = st.selectbox("Online security", ["Yes", "No"])
        paperless_billing = st.checkbox("Paperless billing", value=True)
        phone_service = st.checkbox("Phone service", value=True)

    submitted = st.form_submit_button("Predict churn risk", type="primary")

if submitted:
    total_charges = monthly_charges * max(tenure, 1)

    raw = pd.DataFrame([{
        "customerID": "TEMP",
        "gender": "Female",
        "SeniorCitizen": int(senior_citizen),
        "Partner": "Yes" if partner else "No",
        "Dependents": "Yes" if dependents else "No",
        "tenure": tenure,
        "PhoneService": "Yes" if phone_service else "No",
        "MultipleLines": "No",
        "InternetService": internet_service,
        "OnlineSecurity": online_security if internet_service != "No" else "No internet service",
        "OnlineBackup": "No" if internet_service != "No" else "No internet service",
        "DeviceProtection": "No" if internet_service != "No" else "No internet service",
        "TechSupport": tech_support if internet_service != "No" else "No internet service",
        "StreamingTV": "No" if internet_service != "No" else "No internet service",
        "StreamingMovies": "No" if internet_service != "No" else "No internet service",
        "Contract": contract,
        "PaperlessBilling": "Yes" if paperless_billing else "No",
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Churn": "No",  # placeholder, dropped after cleaning
    }])

    cleaned = clean(raw)
    engineered = engineer_features(cleaned)
    engineered = engineered.drop(columns=["customerID", "Churn"], errors="ignore")

    # Align columns to exactly match training-time features
    for col in feature_names:
        if col not in engineered.columns:
            engineered[col] = 0
    engineered = engineered[feature_names]

    proba = model.predict_proba(engineered)[0, 1]

    st.divider()
    risk_color = "🔴" if proba > 0.5 else ("🟡" if proba > 0.3 else "🟢")
    st.metric("Churn probability", f"{proba:.0%}", delta=None)
    st.write(f"{risk_color} **Risk level:** {'High' if proba > 0.5 else ('Medium' if proba > 0.3 else 'Low')}")

    st.subheader("Top factors driving this prediction")
    reasons = explainer.top_reasons(engineered, top_n=5)
    if reasons:
        for name, value in reasons:
            st.write(f"- {format_reason(name, value)}")
    else:
        st.write("Explainability unavailable — install `shap` for detailed reasons.")

st.divider()
st.caption(
    "Model card & limitations: this model is trained on historical telecom "
    "customer data. Predictions are estimates, not guarantees, and accuracy "
    "will vary on data from other industries or companies."
)
