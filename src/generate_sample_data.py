"""
Generates a synthetic customer churn dataset that mirrors the structure
and patterns of the real IBM/Kaggle Telco Customer Churn dataset.

This is ONLY for developing and testing the pipeline before you plug in
the real dataset. See README.md for how to download the real one.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 7000

def make_dataset(n=N):
    customer_id = [f"CUST-{i:05d}" for i in range(n)]
    gender = np.random.choice(["Male", "Female"], n)
    senior_citizen = np.random.choice([0, 1], n, p=[0.84, 0.16])
    partner = np.random.choice(["Yes", "No"], n, p=[0.48, 0.52])
    dependents = np.random.choice(["Yes", "No"], n, p=[0.3, 0.7])

    tenure = np.random.gamma(shape=2.0, scale=15, size=n).astype(int)
    tenure = np.clip(tenure, 0, 72)

    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.24, 0.21]
    )
    paperless_billing = np.random.choice(["Yes", "No"], n, p=[0.59, 0.41])
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n, p=[0.34, 0.23, 0.22, 0.21]
    )

    phone_service = np.random.choice(["Yes", "No"], n, p=[0.9, 0.1])
    multiple_lines = np.where(
        phone_service == "No", "No phone service",
        np.random.choice(["Yes", "No"], n, p=[0.42, 0.58])
    )
    internet_service = np.random.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22])

    def internet_dependent_feature(p_yes):
        return np.where(
            internet_service == "No", "No internet service",
            np.random.choice(["Yes", "No"], n, p=[p_yes, 1 - p_yes])
        )

    online_security = internet_dependent_feature(0.29)
    online_backup = internet_dependent_feature(0.34)
    device_protection = internet_dependent_feature(0.34)
    tech_support = internet_dependent_feature(0.29)
    streaming_tv = internet_dependent_feature(0.38)
    streaming_movies = internet_dependent_feature(0.39)

    base_charge = np.where(internet_service == "Fiber optic", 70,
                   np.where(internet_service == "DSL", 45, 20))
    addon_count = (
        (online_security == "Yes").astype(int) + (online_backup == "Yes").astype(int) +
        (device_protection == "Yes").astype(int) + (tech_support == "Yes").astype(int) +
        (streaming_tv == "Yes").astype(int) + (streaming_movies == "Yes").astype(int)
    )
    monthly_charges = base_charge + addon_count * 5 + np.random.normal(0, 5, n)
    monthly_charges = np.clip(monthly_charges, 18, 120).round(2)
    total_charges = (monthly_charges * tenure + np.random.normal(0, 20, n)).clip(min=0).round(2)

    # Build churn probability from realistic risk factors, then sample churn
    risk = (
        0.35 * (contract == "Month-to-month")
        + 0.15 * (internet_service == "Fiber optic")
        + 0.10 * (payment_method == "Electronic check")
        + 0.15 * (tenure < 12)
        - 0.10 * (contract == "Two year")
        - 0.08 * (tech_support == "Yes")
        - 0.08 * (online_security == "Yes")
        + 0.05 * (senior_citizen == 1)
        - 0.05 * (partner == "Yes")
    )
    churn_prob = 1 / (1 + np.exp(-(risk * 4 - 2.3)))  # squash into a probability, calibrated to ~26% churn
    churn = np.random.binomial(1, churn_prob)
    churn_label = np.where(churn == 1, "Yes", "No")

    df = pd.DataFrame({
        "customerID": customer_id,
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Churn": churn_label,
    })
    return df

if __name__ == "__main__":
    df = make_dataset()
    out_path = "data/telco_churn_sample.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(f"Churn rate: {(df['Churn'] == 'Yes').mean():.1%}")
