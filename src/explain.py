"""
Explainability layer: given a trained model and a customer's features,
returns the top factors driving that customer's churn prediction.

Uses SHAP when available (pip install shap). Falls back to the model's
built-in feature_importances_ so the app still runs without it.
"""
import numpy as np
import pandas as pd

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


class ChurnExplainer:
    def __init__(self, model, feature_names):
        self.model = model
        self.feature_names = feature_names
        if HAS_SHAP:
            self.explainer = shap.TreeExplainer(model)
        else:
            self.explainer = None

    def top_reasons(self, X_row: pd.DataFrame, top_n: int = 5):
        """Returns a list of (feature_name, contribution) for one customer,
        sorted by absolute impact on the churn prediction, largest first."""
        if HAS_SHAP:
            shap_values = self.explainer.shap_values(X_row)
            values = shap_values[0] if isinstance(shap_values, list) else shap_values[0]
            pairs = list(zip(self.feature_names, values))
        else:
            # Fallback: use global feature importances scaled by the
            # customer's own feature values as a rough per-customer proxy.
            importances = getattr(self.model, "feature_importances_", None)
            if importances is None:
                return []
            row_values = X_row.iloc[0].values
            contributions = importances * (row_values - row_values.mean())
            pairs = list(zip(self.feature_names, contributions))

        pairs.sort(key=lambda p: abs(p[1]), reverse=True)
        return pairs[:top_n]


def format_reason(feature_name: str, value: float) -> str:
    direction = "increases" if value > 0 else "decreases"
    clean_name = feature_name.replace("_", " ")
    return f"{clean_name} {direction} churn risk"
