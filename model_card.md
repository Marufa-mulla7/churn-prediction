# Model Card: Churn Prediction Model

## What it does
Predicts the probability that a customer will churn (cancel their service)
based on account, billing, and service-usage attributes, and highlights the
top factors driving each individual prediction.

## Intended use
A prioritization tool for retention/customer-success teams — flags customers
worth proactive outreach. **Not** intended as the sole basis for automated
decisions (e.g. auto-cancelling accounts, denying service).

## Training data
- Source: Telco Customer Churn dataset (IBM/Kaggle), ~7,000 customer records
  from a single telecom provider
- Features: demographics, account tenure, contract type, billing method,
  and subscribed services
- Target: binary churn label (Yes/No), ~26% positive rate

## Model
- Baseline: Logistic Regression with balanced class weights
- Final model: XGBoost classifier, tuned for recall on the minority
  (churn) class via `scale_pos_weight`
- Evaluation: precision, recall, F1, and ROC-AUC on a held-out 20% test
  split (accuracy alone is misleading here due to class imbalance)

## Explainability
Uses SHAP (TreeExplainer) to attribute each prediction to specific feature
contributions, so a retention rep sees *why* a customer is flagged, not
just a probability.

## Known limitations
- **Single-industry, single-company data.** Trained on one telecom
  provider's data — will not generalize reliably to other industries or
  even other telecom companies without retraining.
- **No temporal validation.** The dataset is a snapshot, not a time
  series — the model hasn't been tested on how churn patterns change
  over time (seasonality, pricing changes, market shifts).
- **Correlation, not causation.** SHAP explains what the model
  associates with churn, not necessarily the true causal driver. E.g.
  "month-to-month contract" correlates with churn but may itself be a
  symptom of dissatisfaction rather than the cause.
- **Class imbalance tradeoffs.** The model is tuned to catch more
  true churners (higher recall), which means it will also flag some
  customers who wouldn't have churned (lower precision) — a deliberate
  tradeoff for a retention use case, but worth knowing before use in a
  context where false positives are costly (e.g. unwanted discounting).
- **No fairness/bias audit performed.** Before using this in any
  real customer-facing decision, it should be audited for disparate
  impact across demographic groups (e.g. age, gender).

## Maintenance
This is a portfolio/learning project, not a production system. If adapting
it for real use, retrain periodically as customer behavior and market
conditions shift.
